# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Random-number generator model of ADR-0016 (ROADMAP 9.1; TST-006, NUM-042, NUM-043, API-011).

Everything here is exact integer or rational arithmetic, or mpmath at stated precision:

* :func:`philox4x64` -- Philox4x64-R from Salmon, Moraes, Dror and Shaw (2011), checked against the
  Random123 known-answer vectors (:data:`KAT`) and, over long streams, against NumPy's
  ``numpy.random.Philox`` (:data:`STREAM_CASES`; the comparison itself runs in ``rng-verify
  --numpy``).
* :func:`splitmix_s` and :func:`key_from_seed` -- the SplitMix64 key derivation of ADR-0016, with
  known answers from the public-domain reference (:data:`SPLITMIX_REF`) and its inverse
  (:func:`splitmix_s_inverse`), which proves the map a bijection by construction.
* :func:`uniform` -- the exact conversions to [0, 1), (0, 1] and (0, 1) for f64, double-double and
  f128 (:data:`BITS`), returning exact rationals and the double-double pair by Fast2Sum.
* :func:`lemire` -- Lemire's Algorithm 5 on L-bit words, with exhaustive uniformity counts.
* :func:`box_muller_model` -- the normal-variate model at 53 and 106 bits, correctly rounded and
  with every operation at its registered bound, against an mpmath reference at REF_BITS bits.

Clean room (ADR-0004): written from the papers cited in ADR-0016; the reference implementations
named below were run as oracles (their outputs recorded with provenance), not copied.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction

import mpmath
from mpmath import mp, mpf

MASK64 = (1 << 64) - 1

# --- Philox4x64 (Salmon et al. 2011) -------------------------------------------------------------

#: Multipliers of Philox-4x64 (Salmon et al. 2011, section 5.1: "for Philox 4x64, 0xCA5A826395121157
#: and 0xD2E7470EE14C6C93"); M0 multiplies counter word 0, M1 counter word 2 (fixed by the KATs).
PHILOX_M0 = 0xD2E7470EE14C6C93
PHILOX_M1 = 0xCA5A826395121157
#: Weyl key-bump constants (the paper's ARS round-key constants, the golden ratio and sqrt(3) - 1;
#: W0 is added to key word 0, W1 to key word 1, between consecutive rounds: fixed by the KATs).
PHILOX_W0 = 0x9E3779B97F4A7C15
PHILOX_W1 = 0xBB67AE8584CAA73B
#: Round count of Philox4x64-10.
ROUNDS = 10


def philox_round(x: Sequence[int], k: Sequence[int]) -> list[int]:
    """One Philox-4x64 round: two 64x64->128 products, xors with the key and a word permutation."""
    p0 = PHILOX_M0 * x[0]
    p1 = PHILOX_M1 * x[2]
    return [
        ((p1 >> 64) ^ x[1] ^ k[0]) & MASK64,
        p1 & MASK64,
        ((p0 >> 64) ^ x[3] ^ k[1]) & MASK64,
        p0 & MASK64,
    ]


def philox4x64(counter: Sequence[int], key: Sequence[int], rounds: int = ROUNDS) -> list[int]:
    """Philox4x64-R of a 256-bit counter (four words) under a 128-bit key (two words).

    The key is bumped by the Weyl constants before every round but the first (R - 1 bumps).
    """
    x = [c & MASK64 for c in counter]
    k = [key[0] & MASK64, key[1] & MASK64]
    for r in range(rounds):
        if r:
            k = [(k[0] + PHILOX_W0) & MASK64, (k[1] + PHILOX_W1) & MASK64]
        x = philox_round(x, k)
    return x


def counter_add(counter: Sequence[int], n: int) -> list[int]:
    """Return the 256-bit counter plus n, with carry across its words, modulo 2^256."""
    v = sum((c & MASK64) << (64 * i) for i, c in enumerate(counter))
    v = (v + n) % (1 << 256)
    return [(v >> (64 * i)) & MASK64 for i in range(4)]


def stream_words(key: Sequence[int], counter: Sequence[int], blocks: int) -> Iterator[int]:
    """Yield the words of `blocks` consecutive blocks from `counter`, four per block, in order."""
    for i in range(blocks):
        yield from philox4x64(counter_add(counter, i), key)


def words_sha256(words: Iterable[int]) -> str:
    """SHA-256 over the words as little-endian 64-bit integers."""
    h = hashlib.sha256()
    for w in words:
        h.update(w.to_bytes(8, "little"))
    return h.hexdigest()


#: Source of the known-answer vectors: Random123's ``tests/kat_vectors`` (D. E. Shaw Research,
#: BSD-3-Clause, "Copyright 2010-2012, D. E. Shaw Research. All rights reserved."), retrieved
#: 2026-12-23 at the commit below; the file's SHA-256 pins the copy the records were taken from.
KAT_URL = (
    "https://raw.githubusercontent.com/DEShawResearch/random123/"
    "9545ff6413f258be2f04c1d319d99aaef7521150/tests/kat_vectors"
)
KAT_COMMIT = "9545ff6413f258be2f04c1d319d99aaef7521150"
KAT_SHA256 = "aab5ebabf40003f63d6d87b24cbd2c8a02652e00cf8bad64226fd50586929183"
KAT_RETRIEVED = "2026-12-23"


@dataclass(frozen=True)
class Kat:
    """One known-answer record of the ``philox4x64`` lines of ``kat_vectors``."""

    rounds: int
    counter: tuple[int, int, int, int]
    key: tuple[int, int]
    expected: tuple[int, int, int, int]
    line: int


def _kat(rounds: int, words: str, line: int) -> Kat:
    v = [int(t, 16) for t in words.split()]
    return Kat(rounds, (v[0], v[1], v[2], v[3]), (v[4], v[5]), (v[6], v[7], v[8], v[9]), line)


_PI_CTR_KEY = (
    "243f6a8885a308d3 13198a2e03707344 a4093822299f31d0 082efa98ec4e6c89 "
    "452821e638d01377 be5466cf34e90c6c "
)
_ZERO = "0000000000000000 " * 6
_ONES = "ffffffffffffffff " * 6

#: The six ``philox4x64`` records of ``kat_vectors`` (lines 38-43): counter, key, expected output.
KAT: tuple[Kat, ...] = (
    _kat(7, _ZERO + "5dc8ee6268ec62cd 139bc570b6c125a0 84d6deb4fb65f49e aff7583376d378c2", 38),
    _kat(7, _ONES + "071dd84367903154 48e2bbdc722b37d1 6afa9890bb89f76c 9194c8d8ada56ac7", 39),
    _kat(
        7, _PI_CTR_KEY + "513a366704edf755 f05d9924c07044d3 bef2cb9cbea74c6c 8db948de4caa1f8a", 40
    ),
    _kat(10, _ZERO + "16554d9eca36314c db20fe9d672d0fdc d7e772cee186176b 7e68b68aec7ba23b", 41),
    _kat(10, _ONES + "87b092c3013fe90b 438c3c67be8d0224 9cc7d7c69cd777b6 a09caebf594f0ba0", 42),
    _kat(
        10, _PI_CTR_KEY + "a528f45403e61d95 38c72dbd566e9788 a5a1610e72fd18b5 57bd43b5e52b7fe6", 43
    ),
)


def kat_failures() -> list[str]:
    """Every known-answer record whose output :func:`philox4x64` does not reproduce."""
    out = []
    for k in KAT:
        got = tuple(philox4x64(k.counter, k.key, k.rounds))
        if got != k.expected:
            out.append(f"kat_vectors line {k.line}: Philox4x64-{k.rounds} gives {got}")
    return out


@dataclass(frozen=True)
class StreamCase:
    """A long-stream cross-check case: blocks from `counter` under `key`, and their SHA-256."""

    name: str
    key: tuple[int, int]
    counter: tuple[int, int, int, int]
    blocks: int
    sha256: str
    small: bool


_M = MASK64
#: Cross-check cases (several keys, counters and carries across all four counter words, the
#: 2^256 wrap). The SHA-256 of each stream's words was computed by :func:`stream_words` and found
#: equal to NumPy 2.2.6's ``numpy.random.Philox`` (BSD-3-Clause) on 2026-12-23. NumPy increments its
#: counter before producing a block, so its state counter is set to `counter` - 1 for a
#: like-for-like comparison (``rng-verify --numpy`` repeats it).
STREAM_CASES: tuple[StreamCase, ...] = (
    StreamCase(
        "zero",
        (0, 0),
        (0, 0, 0, 0),
        1 << 20,
        "439e5245d89a67677e83448c3d336dd821a1aa807516067e90cc40d853bc3910",
        False,
    ),
    StreamCase(
        "pi-key",
        (0x452821E638D01377, 0xBE5466CF34E90C6C),
        (0x243F6A8885A308D3, 0x13198A2E03707344, 0xA4093822299F31D0, 0x082EFA98EC4E6C89),
        1 << 20,
        "2132868d38f91b963a9388324dad0d1636c444eeae25b9fda78c42db4a9592e1",
        False,
    ),
    StreamCase(
        "seeded",
        (0x0123456789ABCDEF, 0xFEDCBA9876543210),
        (5, 0, 0, 0),
        1 << 20,
        "bce2dabfb7edc2471c1a779724129384bfcb1e548d9af1900bc9a50211431dc8",
        False,
    ),
    StreamCase(
        "carry-1",
        (1, 2),
        (_M - 3, 0, 0, 0),
        4096,
        "1fd6595bb404ed39772639a83019ea76b9a3cd1e8c4496faf595077f13262486",
        True,
    ),
    StreamCase(
        "carry-2",
        (3, 4),
        (_M - 3, _M, 0, 0),
        4096,
        "5c709f1231e67c1f6e2a06e88c4da0ee227fc2c567ef1422a569fae08acb2fd2",
        True,
    ),
    StreamCase(
        "carry-3",
        (5, 6),
        (_M - 3, _M, _M, 0),
        4096,
        "92cf71411031cfb2c651a3825a60a6639e5b4b4f0c5f20abcc4af8157fd5b7fa",
        True,
    ),
    StreamCase(
        "wrap",
        (7, 8),
        (_M - 3, _M, _M, _M),
        4096,
        "0f0b43611079c07d3506b6c0c7cc111b9803912f9a669f1e44effd93b48e7180",
        True,
    ),
)


def stream_case_sha256(case: StreamCase) -> str:
    """SHA-256 of the words of a cross-check case by :func:`stream_words`."""
    return words_sha256(stream_words(case.key, case.counter, case.blocks))


# --- SplitMix64 key derivation (ADR-0016, C2) -----------------------------------------------------

#: The golden gamma of Steele, Lea and Flood (2014), GOLDEN_GAMMA = 0x9e3779b97f4a7c15 ("the odd
#: integer closest to 2^64/phi").
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
#: The output mix of the public-domain reference (S. Vigna, splitmix64.c): David Stafford's Mix13
#: variant of the MurmurHash3 finaliser, the paper's ``mix64variant13`` (Figure 16); the paper's own
#: ``nextLong`` uses ``mix64`` (the MurmurHash3 finaliser, shifts 33/33/33) instead.
SPLITMIX_SHIFTS = (30, 27, 31)
SPLITMIX_MULS = (0xBF58476D1CE4E5B9, 0x94D049BB133111EB)
#: Reference implementation run for the known answers (public domain / CC0).
SPLITMIX_URL = "https://prng.di.unimi.it/splitmix.c"  # splitmix64.c 301-redirects here
SPLITMIX_SHA256 = "920282fcf60da413d5d823b4049b4962db16816de59d5cc63507d816f2938742"
SPLITMIX_RETRIEVED = "2026-12-23"
#: The paper (author's copy) the constants were checked against.
SPLITMIX_PAPER_URL = "https://gee.cs.oswego.edu/dl/papers/oopsla14.pdf"
SPLITMIX_PAPER_SHA256 = "b649fa7c2462ef14ac4647d1b50481400ea622fe58e23fae7a0651d36338bdc1"

#: Known answers: state x, then the reference's first and second ``next()`` from state x (compiled
#: with gcc 13.3.0 -O2 and run on 2026-12-23); S(x) is the first.
SPLITMIX_REF: tuple[tuple[int, int, int], ...] = (
    (0x0000000000000000, 0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4),
    (0x0000000000000001, 0x910A2DEC89025CC1, 0xBEEB8DA1658EEC67),
    (0x0000000000000002, 0x975835DE1C9756CE, 0xBFC846100BFC1E42),
    (0xFFFFFFFFFFFFFFFF, 0xE4D971771B652C20, 0xE99FF867DBF682C9),
    (0x9E3779B97F4A7C15, 0x6E789E6AA1B965F4, 0x06C45D188009454F),
    (0x8000000000000000, 0x481EC0A212A9F3DB, 0xC46FA638A6309012),
    (0x0000000100000000, 0xC42C5A1AA3820138, 0x37AD5FDD5756BD3D),
    (0x0123456789ABCDEF, 0x157A3807A48FAA9D, 0xD573529B34A1D093),
    (0xFEDCBA9876543210, 0x7AE893B5E32FEE86, 0x09362A7A549A2689),
    (0x61C8864680B583EB, 0x0000000000000000, 0xE220A8397B1DCDAF),
)


def splitmix_mix(z: int) -> int:
    """Stafford's Mix13 on a 64-bit word (a bijection)."""
    a, b, c = SPLITMIX_SHIFTS
    z = ((z ^ (z >> a)) * SPLITMIX_MULS[0]) & MASK64
    z = ((z ^ (z >> b)) * SPLITMIX_MULS[1]) & MASK64
    return z ^ (z >> c)


def splitmix_s(x: int) -> int:
    """S(x): the first SplitMix64 output from state x, Mix13(x + gamma mod 2^64)."""
    return splitmix_mix((x + SPLITMIX_GAMMA) & MASK64)


def _unxorshift(y: int, s: int) -> int:
    """Inverse of y = x ^ (x >> s) on 64-bit words."""
    x = y
    for _ in range(64 // s + 1):
        x = y ^ (x >> s)
    return x & MASK64


def splitmix_s_inverse(y: int) -> int:
    """Invert :func:`splitmix_s`; every step is invertible, so S is a bijection."""
    a, b, c = SPLITMIX_SHIFTS
    z = _unxorshift(y, c)
    z = (z * pow(SPLITMIX_MULS[1], -1, 1 << 64)) & MASK64
    z = _unxorshift(z, b)
    z = (z * pow(SPLITMIX_MULS[0], -1, 1 << 64)) & MASK64
    z = _unxorshift(z, a)
    return (z - SPLITMIX_GAMMA) & MASK64


def key_from_seed(seed: int, stream: int) -> tuple[int, int]:
    """``Key::from_seed(seed, stream)`` of ADR-0016: (S(seed), S(stream))."""
    return (splitmix_s(seed), splitmix_s(stream))


def splitmix_failures(samples: int = 4096) -> list[str]:
    """Known answers reproduced, and S^-1(S(x)) = x over edge and seeded words."""
    out = []
    for x, first, second in SPLITMIX_REF:
        if splitmix_s(x) != first or splitmix_s((x + SPLITMIX_GAMMA) & MASK64) != second:
            out.append(f"splitmix64 reference state {x:#018x} not reproduced")
    xs = [0, 1, MASK64, SPLITMIX_GAMMA, 1 << 63] + [1 << i for i in range(64)]
    rng = _seeded(b"rng:splitmix-inverse")
    xs += [next(rng) for _ in range(samples)]
    for x in xs:
        if splitmix_s_inverse(splitmix_s(x)) != x:
            out.append(f"S^-1(S({x:#018x})) != x")
    return out


def _seeded(label: bytes) -> Iterator[int]:
    """Yield a deterministic stream of 64-bit words: SHA-256 counter mode over a label."""
    for i in itertools.count():
        d = hashlib.sha256(label + i.to_bytes(8, "little")).digest()
        for j in range(0, 32, 8):
            yield int.from_bytes(d[j : j + 8], "little")


# --- Exact uniform conversions (ADR-0016, D1) ----------------------------------------------------

#: Significand bits per backend.
BITS = {"F64": 53, "DD": 106, "F128": 113}
INTERVALS = ("co", "oc", "oo")  # [0, 1), (0, 1], (0, 1)


def uniform_numerator(
    backend: str,
    interval: str,
    words: Sequence[int],
    word_bits: int = 64,
    bits: int | None = None,
) -> tuple[int, int]:
    """Return (numerator N, exponent E) of the uniform u = N 2^-E from the backend's input words.

    f64 uses one word, double-double and f128 two. [0, 1) and (0, 1] draw `bits` bits (BITS of
    the backend by default), (0, 1) one bit fewer (odd numerators, ADR-0016 review R1). f64 keeps
    the top `bits` of its word; double-double the top half of `bits` of each word; f128 all of the
    first word and the top bits of the second. `word_bits` and `bits` default to the real 64-bit
    words and the backend's precision; smaller values run the same code on a reduced width.
    """
    w = word_bits
    p = BITS[backend] if bits is None else bits
    if backend == "F64":
        top, drop = words[0] >> (w - p), words[0] >> (w - p + 1)
    elif backend == "DD":
        h = p // 2
        top = ((words[0] >> (w - h)) << h) | (words[1] >> (w - h))
        drop = ((words[0] >> (w - h)) << (h - 1)) | (words[1] >> (w - h + 1))
    else:
        top = (words[0] << (p - w)) | (words[1] >> (2 * w - p))
        drop = (words[0] << (p - w - 1)) | (words[1] >> (2 * w - p + 1))
    if interval == "co":
        return top, p
    if interval == "oc":
        return top + 1, p
    return 2 * drop + 1, p


def uniform(backend: str, interval: str, words: Sequence[int]) -> Fraction:
    """Return the exact uniform of `words` (an exact dyadic rational)."""
    n, e = uniform_numerator(backend, interval, words)
    return Fraction(n, 1 << e)


def uniform_dd_pair(interval: str, words: Sequence[int]) -> tuple[float, float]:
    """Return the double-double uniform as ADR-0016 forms it (a 2^-53 + low part, Fast2Sum)."""
    a = words[0] >> 11
    if interval == "co":
        low = Fraction(words[1] >> 11, 1 << 106)
    elif interval == "oc":
        low = Fraction((words[1] >> 11) + 1, 1 << 106)
    else:
        low = Fraction(2 * (words[1] >> 12) + 1, 1 << 106)
    x, y = float(Fraction(a, 1 << 53)), float(low)
    if Fraction(x) != Fraction(a, 1 << 53) or Fraction(y) != low:
        raise ArithmeticError("a part of the double-double uniform is not exact")
    s = x + y  # Fast2Sum (|x| >= |y| or x = 0)
    t = y - (s - x)
    return s, t


def interval_facts(backend: str, interval: str) -> tuple[int, Fraction, Fraction]:
    """Return (number of values, smallest, largest) of an interval and backend."""
    p = BITS[backend]
    if interval == "co":
        return 1 << p, Fraction(0), Fraction((1 << p) - 1, 1 << p)
    if interval == "oc":
        return 1 << p, Fraction(1, 1 << p), Fraction(1)
    return 1 << (p - 1), Fraction(1, 1 << p), Fraction((1 << p) - 1, 1 << p)


def boundary_words(backend: str) -> list[list[int]]:
    """Input words at the ends of every interval and straddling the 11- and 12-bit drops."""
    n = 1 if backend == "F64" else 2
    singles = [0, MASK64, 1 << 11, (1 << 11) - 1, 1 << 12, (1 << 12) - 1, 1 << 63, MASK64 - 1]
    return [list(t) for t in itertools.product(singles, repeat=n)]


def _representable(x: Fraction, p: int) -> bool:
    """Tell whether x has at most p significant bits (x a dyadic rational)."""
    if x == 0:
        return True
    n, d = x.numerator, x.denominator
    while n % 2 == 0:
        n //= 2
    return abs(n).bit_length() <= p and (d & (d - 1)) == 0


def conversion_failures(samples: int = 2048) -> list[str]:
    """Exactness, interval membership and the interval facts, on boundary and seeded words.

    For double-double the check is on the full pair (hi + lo): a value just below 1 renormalises to
    hi = 1.0 with a negative lo (e.g. 1 - 2^-106 is (1.0, -2^-106)), so hi alone may equal 1.
    """
    out = []
    rng = _seeded(b"rng:conversions")
    for backend, bits in BITS.items():
        n = 1 if backend == "F64" else 2
        cases = boundary_words(backend) + [[next(rng) for _ in range(n)] for _ in range(samples)]
        for interval in INTERVALS:
            _, lo, hi = interval_facts(backend, interval)
            for w in cases:
                u = uniform(backend, interval, w)
                if not lo <= u <= hi:
                    out.append(f"{backend} {interval} {w}: {u} outside [{lo}, {hi}]")
                if interval == "oo" and u in (0, 1):
                    out.append(f"{backend} oo {w}: an endpoint")
                num, _ = uniform_numerator(backend, interval, w)
                if interval == "oo" and num % 2 == 0:
                    out.append(f"{backend} oo {w}: even numerator")
                if not _representable(u, bits):
                    out.append(f"{backend} {interval} {w}: not exact in {bits} bits")
                if backend == "F64" and Fraction(float(u)) != u:
                    out.append(f"F64 {interval} {w}: float() not exact")
                if backend == "DD":
                    s, t = uniform_dd_pair(interval, w)
                    if Fraction(s) + Fraction(t) != u:
                        out.append(f"DD {interval} {w}: Fast2Sum pair is not the exact sum")
                    if s != s + t:
                        out.append(f"DD {interval} {w}: pair not normalised")
            # The extreme words reach the smallest and largest value.
            values = [uniform(backend, interval, w) for w in boundary_words(backend)]
            if min(values) != lo or max(values) != hi:
                out.append(f"{backend} {interval}: boundary words miss {lo} or {hi}")
    return out


def dd_near_one() -> tuple[float, float]:
    """Return the largest double-double [0, 1) uniform, 1 - 2^-106, as its normalised pair."""
    return uniform_dd_pair("co", [MASK64, MASK64])


def preimage_count(
    backend: str, interval: str, word_bits: int = 64, bits: int | None = None
) -> int:
    """Return the number of input word tuples per value, 2^(words x W) / (number of values).

    :func:`reduced_preimage_failures` counts it exhaustively on reduced widths through the real
    conversion code.
    """
    words = 1 if backend == "F64" else 2
    p = BITS[backend] if bits is None else bits
    count = 1 << (p - (interval == "oo"))
    return (1 << (word_bits * words)) // count


#: Reduced widths of the exhaustive count: backend -> (word bits W, precision P).
REDUCED = {"F64": (12, 5), "DD": (8, 6), "F128": (6, 9)}


def reduced_preimage_failures() -> list[str]:
    """Count exhaustively on reduced widths through :func:`uniform_numerator` (bias 0).

    Every input word tuple of W-bit words is converted by the real code with precision P; the
    numerators must be exactly the interval's set (0..2^P - 1, 1..2^P, or the odd numbers below
    2^P) and every one must have :func:`preimage_count` preimages.
    """
    out = []
    for backend, (w_bits, p) in REDUCED.items():
        n = 1 if backend == "F64" else 2
        for interval in INTERVALS:
            counts: dict[int, int] = {}
            for t in itertools.product(range(1 << w_bits), repeat=n):
                num, _ = uniform_numerator(backend, interval, t, w_bits, p)
                counts[num] = counts.get(num, 0) + 1
            if interval == "co":
                expected_set = set(range(1 << p))
            elif interval == "oc":
                expected_set = set(range(1, (1 << p) + 1))
            else:
                expected_set = set(range(1, 1 << p, 2))
            if set(counts) != expected_set:
                out.append(f"reduced width {backend} {interval}: wrong set of numerators")
            want = preimage_count(backend, interval, w_bits, p)
            if set(counts.values()) != {want}:
                out.append(f"reduced width {backend} {interval}: preimage counts are not {want}")
    return out


# --- Integers in a range: Lemire 2019, Algorithm 5 -----------------------------------------------


def lemire_threshold(s: int, bits: int = 64) -> int:
    """Return the rejection threshold t = (2^L - s) mod s = 2^L mod s (Lemire 2019, Lemma 4.1)."""
    if not 0 < s < (1 << bits):
        raise ValueError("s outside [1, 2^L)")
    return ((1 << bits) - s) % s


def lemire(words: Iterator[int], s: int, bits: int = 64) -> tuple[int, int]:
    """Lemire's Algorithm 5 on L-bit words: (value in [0, s), number of words consumed)."""
    t = lemire_threshold(s, bits)
    used = 0
    while True:
        x = next(words)
        used += 1
        m = x * s
        if (m & ((1 << bits) - 1)) >= t:
            return m >> bits, used


def lemire_exhaustive_failures(bits: int, sizes: Iterable[int]) -> list[str]:
    """Count exhaustively over every L-bit word (zero bias).

    Each value of [0, s) must have floor(2^L / s) accepted preimages, and exactly 2^L mod s words
    are rejected.
    """
    out = []
    full = 1 << bits
    for s in sizes:
        counts = [0] * s
        rejected = 0
        for x in range(full):
            try:
                value, _ = lemire(iter([x]), s, bits)
            except StopIteration:  # x rejected: the method asks for another word
                rejected += 1
                continue
            counts[value] += 1
        if set(counts) != {full // s} or rejected != full % s:
            out.append(f"L = {bits}, s = {s}: counts {sorted(set(counts))}, rejected {rejected}")
    return out


#: Sizes counted exhaustively on 16-bit words (all sizes on 8-bit words).
LEMIRE_SIZES_16 = (1, 2, 3, 5, 7, 100, 255, 256, 257, 1000, 4097, 21845, 32768, 32769, 65535)
#: 64-bit sizes whose thresholds the generator prints (registered as rows in 9.2).
LEMIRE_SIZES_64 = (1, 2, 3, 10, 1000, (1 << 32) + 1, (1 << 63) - 1, 1 << 63, (1 << 63) + 1, MASK64)


# --- Box-Muller (ADR-0016, F1) --------------------------------------------------------------------

#: Bits of the mpmath reference.
REF_BITS = 320
#: The crate's double-double pi (``DoubleDouble::PI``: hi = binary64 pi,
#: lo = 1.2246467991473532e-16).
PI_DD = Fraction(3.141592653589793) + Fraction(1.2246467991473532e-16)
#: Registered bounds the model reads (u^2 = 2^-106 relative unless stated; F64 in ulp).
DD_LN, DD_SQRT, DD_MUL = 128.0, 3.125, 5.0  # REAL-DD-LN/SQRT/MUL-REL-ERR
DD_SIN_SMALL, DD_COS_ABS = 64.0, 128.0  # REAL-DD-SIN-SMALL-REL-ERR (relative), -COS-ABS-ERR
F64_LN_ULP = 1.0  # REAL-F64-LN-ULP (sqrt is correctly rounded: REAL-F64-SQRT-ULP 0.5)
BOUND_ROWS = (
    "REAL-F64-LN-ULP",
    "REAL-F64-SQRT-ULP",
    "REAL-DD-LN-REL-ERR",
    "REAL-DD-SQRT-REL-ERR",
    "REAL-DD-MUL-REL-ERR",
    "REAL-DD-SIN-SMALL-REL-ERR",
    "REAL-DD-COS-ABS-ERR",
)


def _round(x: mpf, p: int) -> mpf:
    with mp.workprec(p):
        return +x


def _op(exact: mpf, sign: int, bound: float, absolute: bool = False) -> mpf:
    """Model one double-double operation.

    Correctly rounded to 106 bits (sign 0), or the exact result moved by its registered bound (sign
    +1 or -1; not rounded again: the bound is the operation's whole error).
    """
    if sign == 0:
        return _round(exact, 106)
    move = sign * bound * mpf(2) ** -106
    return exact + move if absolute else exact * (1 + move)


def octant(j: int, e: int) -> tuple[int, int, int]:
    """(q, numerator, exponent) of the exact reduction of 2 pi u, u = j 2^-e in [0, 1).

    2 pi u = (pi / 4)(q + f), f = p 2^-(e - 3); the reduced argument is (pi / 4) phi with phi = f
    for even q and 1 - f for odd q, returned as phi = numerator 2^-(e - 3), in [0, 1] (phi = 1 only
    for odd q and f = 0, the angle an odd multiple of pi/4: ADR-0016 finding F-2, sqrt(1/2)).
    """
    k = e - 3
    q, p = j >> k, j & ((1 << k) - 1)
    num = p if q % 2 == 0 else (1 << k) - p
    return q, num, k


#: (sin, cos) of the full angle from (s, c) of the reduced argument, per octant: (index, sign) for
#: sin then cos, index 0 = s, 1 = c.
OCTANT_MAP = (
    ((0, 1), (1, 1)),
    ((1, 1), (0, 1)),
    ((1, 1), (0, -1)),
    ((0, 1), (1, -1)),
    ((0, -1), (1, -1)),
    ((1, -1), (0, -1)),
    ((1, -1), (0, 1)),
    ((0, -1), (1, 1)),
)


@dataclass(frozen=True)
class Signs:
    """Directions of the at-bound moves (+1 or -1; 0 = correctly rounded)."""

    ln: int = 0
    sqrt: int = 0
    theta: int = 0
    sin: int = 0
    cos: int = 0
    prod: int = 0


def _trig_dd(q: int, num: int, k: int, sg: Signs) -> tuple[mpf, mpf]:
    """(sin, cos) of the full angle in the 106-bit model (the crate's double-double path)."""
    with mp.workprec(REF_BITS):
        return _trig_dd_at(q, num, k, sg)


def _trig_dd_at(q: int, num: int, k: int, sg: Signs) -> tuple[mpf, mpf]:
    if num == 0:
        s, c = mpf(0), mpf(1)
    elif num == (1 << k):  # theta' = pi/4 exactly: the registered sqrt(1/2) (finding F-2)
        s = c = _round(mpmath.sqrt(mpf(1) / 2), 106)
    else:
        pi4 = mpf(PI_DD.numerator) / PI_DD.denominator / 4  # exact (pi_DD scaled by 1/4)
        theta = _op(pi4 * num / mpf(2) ** k, sg.theta, DD_MUL)
        s = _op(mpmath.sin(theta), sg.sin, DD_SIN_SMALL)
        c = _op(mpmath.cos(theta), sg.cos, DD_COS_ABS, absolute=True)
    vals = (s, c)
    (si, ss), (ci, cs) = OCTANT_MAP[q]
    return ss * vals[si], cs * vals[ci]


def box_muller_reference(u1: Fraction, u2: Fraction) -> tuple[mpf, mpf]:
    """Return the exact transform at REF_BITS bits: r = sqrt(-2 ln u1), r (cos, sin)(2 pi u2).

    Independent of the model's octant reduction; the exact zeros of cos and sin at multiples of
    pi/2 are exact zeros here.
    """
    with mp.workprec(REF_BITS):
        r = mpmath.sqrt(-2 * mpmath.log(mpf(u1.numerator) / u1.denominator))
        a = 2 * mpmath.pi * mpf(u2.numerator) / u2.denominator
        c, s = mpmath.cos(a), mpmath.sin(a)
        quarter = 4 * u2  # cos 2 pi u2 = 0 at odd quarter turns, sin at even ones, exactly
        if quarter.denominator == 1:
            if quarter.numerator % 2:
                c = mpf(0)
            else:
                s = mpf(0)
        return r * c, r * s


def box_muller_model(backend: str, k1: int, j2: int, sg: Signs) -> tuple[mpf, mpf]:
    """Return the model's (z1, z2) for u1 = k1 2^-e in (0, 1], u2 = j2 2^-e in [0, 1), e = 53/106.

    f64: ln at most 1 ulp (moved by sg.ln), -2 exact, sqrt and the product correctly rounded, the
    trigonometric values from the double-double path rounded once to binary64. Double-double: every
    operation moved by its registered bound in the direction of `sg`.
    """
    e = BITS[backend]
    with mp.workprec(REF_BITS):
        u1 = mpf(k1) / mpf(2) ** e
        ln_exact = mpmath.log(u1)
        if backend == "F64":
            ln = _round(ln_exact, 53)
            if ln_exact != 0 and sg.ln:
                # at the bound: exactly 1 ulp of the exact result away (REAL-F64-LN-ULP)
                ulp = mpf(2) ** (mpmath.floor(mpmath.log(abs(ln_exact), 2)) - 52)
                ln = ln_exact + sg.ln * F64_LN_ULP * ulp
            r = _round(mpmath.sqrt(-2 * ln), 53)
        else:
            ln = _op(ln_exact, sg.ln, DD_LN)
            r = _op(mpmath.sqrt(-2 * ln), sg.sqrt, DD_SQRT)
        q, num, k = octant(j2 * (1 << (106 - e)), 106)
        s, c = _trig_dd(q, num, k, sg)
        if backend == "F64":
            s, c = _round(s, 53), _round(c, 53)
            return _round(r * c, 53), _round(r * s, 53)
        return _op(r * c, sg.prod, DD_MUL), _op(r * s, sg.prod, DD_MUL)


def stated_bound(backend: str) -> mpf:
    """Return the per-output relative bound of ADR-0016 from the registered rows (in units of u)."""
    with mp.workprec(REF_BITS):
        u = mpf(2) ** -53
        u2 = mpf(2) ** -106
        pi_rel = abs(mpf(PI_DD.numerator) / PI_DD.denominator - mpmath.pi) / mpmath.pi
        eps_theta = (1 + pi_rel) * (1 + DD_MUL * u2) - 1
        trig = max(
            eps_theta + DD_SIN_SMALL * u2,  # sin: relative error of theta' enters with factor <= 1
            eps_theta * mpmath.pi / 4 + DD_COS_ABS * u2 * mpmath.sqrt(2),  # cos >= sqrt(1/2)
        )
        if backend == "F64":
            ln_rel = 2 * u * F64_LN_ULP  # 1 ulp <= 2u relative
            r = max(mpmath.sqrt(1 + ln_rel) * (1 + u), 2 - mpmath.sqrt(1 - ln_rel) * (1 - u)) - 1
            t = (1 + trig) * (1 + u) - 1
            p = u
            unit = u
        else:
            ln_rel = DD_LN * u2
            r = (
                max(
                    mpmath.sqrt(1 + ln_rel) * (1 + DD_SQRT * u2),
                    2 - mpmath.sqrt(1 - ln_rel) * (1 - DD_SQRT * u2),
                )
                - 1
            )
            t = trig
            p = DD_MUL * u2
            unit = u2
        return ((1 + r) * (1 + t) * (1 + p) - 1) / unit


def tail_bound(backend: str) -> mpf:
    """Return the largest |z| of the exact transform: sqrt(-2 ln 2^-e) (smallest (0, 1] value).

    A property of the exact transform only: computed outputs may exceed it by their rounding
    error (:func:`computed_tail_bound`, finding F-8).
    """
    with mp.workprec(REF_BITS):
        return mpmath.sqrt(2 * BITS[backend] * mpmath.log(2))


def computed_tail_bound(backend: str) -> mpf:
    """Return the bound on |z| of computed outputs: the exact tail times (1 + stated bound u)."""
    unit = mpf(2) ** (-53 if backend == "F64" else -106)
    with mp.workprec(REF_BITS):
        return tail_bound(backend) * (1 + registered_bound(backend) * unit)


def registered_bound(backend: str) -> mpf:
    """Return the stated bound rounded up to 8 significant digits (the value 9.2 registers).

    The at-bound model's composition is not strict in its last digits (it may exceed the
    composed bound by about 3e-14 u^2 in double-double), so the registered value is rounded up.
    """
    b = stated_bound(backend)
    with mp.workprec(REF_BITS):
        e = int(mpmath.floor(mpmath.log10(b))) - 7
        return mpmath.ceil(b / mpf(10) ** e) * mpf(10) ** e


def sqrt_half_failures() -> list[str]:
    """Check the sqrt(1/2) case structurally (finding F-2).

    pi_DD / 4 exceeds pi / 4, so the small-sine row does not cover it, and every odd multiple of
    pi / 4 must give |sin| = |cos| = RN106(sqrt(1/2)).
    """
    out = []
    with mp.workprec(REF_BITS):
        if not mpf(PI_DD.numerator) / PI_DD.denominator > mpmath.pi:
            out.append("pi_DD is not above pi")
        half = _round(mpmath.sqrt(mpf(1) / 2), 106)
        for q in (1, 3, 5, 7):
            s, c = _trig_dd(q, 1 << 103, 103, Signs())
            if not abs(s) == abs(c) == half:
                out.append(f"octant {q}: the odd multiple of pi/4 is not the sqrt(1/2) pair")
    return out


def bm_inputs(backend: str, seeded: int) -> list[tuple[int, int]]:
    """(k1, j2) pairs: boundary uniforms and `seeded` pairs from a SHA-256 stream."""
    e = BITS[backend]
    top = 1 << e
    k1s = [1, 2, 3, top // 2, top - 1, top, top - 2]
    j2s = [0, 1, top - 1] + [q * (top >> 3) + d for q in range(8) for d in (-1, 0, 1)]
    j2s = [j for j in j2s if 0 <= j < top]
    pairs = [(k, j) for k in k1s for j in j2s]
    rng = _seeded(f"rng:bm:{backend}".encode())
    for _ in range(seeded):
        if backend == "F64":
            k = (next(rng) >> 11) + 1
            j = next(rng) >> 11
        else:
            k = (((next(rng) >> 11) << 53) | (next(rng) >> 11)) + 1
            j = ((next(rng) >> 11) << 53) | (next(rng) >> 11)
        pairs.append((k, j))
    return pairs


def _rel(model: mpf, exact: mpf, unit: mpf) -> mpf:
    if exact == 0:
        return mpf(0) if model == 0 else mpf("inf")
    return abs(model - exact) / abs(exact) / unit


@dataclass(frozen=True)
class BmResult:
    """Largest per-output relative error (units of u) of the model, and where."""

    backend: str
    cr: mpf
    worst: mpf
    patterns: int
    where: tuple[int, int]
    largest_z: mpf  # largest |z| of the model's outputs (correctly rounded and at the bounds)
    largest_ref: mpf  # largest |z| of the exact transform


def sign_patterns(backend: str) -> list[Signs]:
    """Every sign pattern of the moving operations (F64: ln, theta, sin, cos; DD: all six)."""
    names = (
        ("ln", "theta", "sin", "cos")
        if backend == "F64"
        else ("ln", "sqrt", "theta", "sin", "cos", "prod")
    )
    out = []
    for signs in itertools.product((1, -1), repeat=len(names)):
        out.append(Signs(**dict(zip(names, signs, strict=True))))
    return out


def box_muller_measure(backend: str, seeded: int) -> BmResult:
    """Measure the model against the reference: correctly rounded and at the bounds."""
    e = BITS[backend]
    unit = mpf(2) ** (-53 if backend == "F64" else -106)
    with mp.workprec(REF_BITS):  # abs, max and the error measure at the reference's precision
        return _measure(backend, seeded, e, unit)


def _measure(backend: str, seeded: int, e: int, unit: mpf) -> BmResult:
    cr = worst = largest = largest_ref = mpf(0)
    where = (0, 0)
    patterns = sign_patterns(backend)
    for k1, j2 in bm_inputs(backend, seeded):
        ref = box_muller_reference(Fraction(k1, 1 << e), Fraction(j2, 1 << e))
        largest_ref = max(largest_ref, abs(ref[0]), abs(ref[1]))
        z = box_muller_model(backend, k1, j2, Signs())
        largest = max(largest, abs(z[0]), abs(z[1]))
        cr = max(cr, _rel(z[0], ref[0], unit), _rel(z[1], ref[1], unit))
        for sg in patterns:
            z = box_muller_model(backend, k1, j2, sg)
            largest = max(largest, abs(z[0]), abs(z[1]))
            m = max(_rel(z[0], ref[0], unit), _rel(z[1], ref[1], unit))
            if m > worst:
                worst, where = m, (k1, j2)
    return BmResult(backend, cr, worst, len(patterns), where, largest, largest_ref)


def sha256_text(text: str) -> str:
    """SHA-256 of UTF-8 text (for pinning printed results)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
