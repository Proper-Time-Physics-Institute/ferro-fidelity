# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Reference, plan model, calibration model and bounds of the ADR-0015 FFT (ROADMAP 8.1).

ROADMAP 8.2 registers ``tests/vectors/fft.toml`` and the golden DFT tables from this module; it
commits nothing itself (TST-006: the generator is merged before anything it produces).

**Numbers.** Two arithmetics are used.

* Python floats are IEEE binary64 with round to nearest even, signed zeros, subnormals, overflow to
  infinity and no fused multiply-add: the f64 transform (:func:`radix2_f64`) is therefore an exact
  replay of the operation order ADR-0015 fixes, not an approximation. f64 arithmetic is correctly
  rounded (its registered bounds are 0.5 ulp), so "every operation at its bound" is this replay.
* :class:`BinArith` is binary floating point at ``p`` bits on Python integers (a value is a pair
  ``(m, e)`` meaning ``m * 2**e``), every operation formed exactly and rounded once to nearest even.
  At ``p = 106`` it models double-double arithmetic as :mod:`vectors_gen.dual_model` does (an
  approximation of double-word arithmetic; the exponent range is unbounded, so overflow and
  underflow are not modelled); in ``mode="worst"`` each double-word addition, subtraction,
  multiplication and division is first moved by its whole registered bound (REAL-DD-ADD-REL-ERR,
  -SUB-, -MUL-, -DIV-, read through :func:`vectors_gen.dual_model.base_bounds`) in the sign the
  caller's pattern gives. At ``p = REF_BITS`` it is the reference arithmetic.

**Reference.** The exact DFT of the exactly representable input is computed by the same two
algorithms at :data:`REF_BITS` bits with correctly rounded twiddles and chirps (Theorem 24.2 with
u = 2^-REF_BITS bounds its relative 2-norm error far below 2^-256; :func:`reference_bound`), and
cross-checked against direct summation at :data:`DIRECT_BITS` bits (:func:`direct_dft`), whose
angles 2 pi jk/n are reduced exactly in integers.

**Plans.** Twiddles and chirps follow ADR-0015 "Chirp generation": the angle is reduced exactly in
integers to an octant and theta = (pi/4) p'/den in [0, pi/4]; theta is formed in double-double as
pi_DD x (p'/(4 den)); ``DoubleDouble::sin_cos`` is modelled as the exact value rounded to 106 bits
(``"cr"``) or moved by REAL-DD-SIN-SMALL-REL-ERR (relative) and REAL-DD-COS-ABS-ERR (absolute)
(``"worst"``); the result is converted with ``from_parts`` (rounded once to 53 bits in f64). B is
the double-double radix-2 transform of the conjugate chirp, converted the same way.

**Bounds.** :func:`eps2` is Higham 2002, Theorem 24.2 as ADR-0015 recalls it (the check against
the book itself is an open item of ROADMAP 8.2: it is recalled, and checked here only against
measured errors); :func:`eps_bluestein` is the complete form of ADR-0015's Bluestein bound written
out in this module (first order equal to the ADR's; second-order products kept). The double-double
constants are derived from the registered rows (ADR-0015 amendment of 2026-12-22, F-6; see
:func:`constants`), and :func:`tau` is the absolute term of the no-underflow hypothesis.

mpmath (BSD-3-Clause) is used through its public API only. No FFT implementation was read; the
algorithms are those of ADR-0015 (Cooley and Tukey 1965, Bluestein 1970, Higham 2002 ch. 24).
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache

import mpmath
from mpmath import mp, mpf

from vectors_gen import dual_model as dm

BF = tuple[int, int]
CF = tuple[BF, BF]
CMul = Callable[[float, float, float, float], tuple[float, float]]
Num = mpf

#: Bits of the reference arithmetic (Theorem 24.2 with u = 2^-REF_BITS: error far below 2^-256).
REF_BITS = 320
#: Bits of the direct-summation cross-check.
DIRECT_BITS = 400
#: Bits of the exact sine and cosine before rounding.
TRIG_BITS = 420
#: Bits of the double-double model.
DD_BITS = 106
#: Unit of the double-double rows (u^2 = 2^-106) and of f64 (u = 2^-53).
UNIT = {"F64": mpf(2) ** -53, "DD": mpf(2) ** -106}
BACKENDS = ("F64", "DD")
#: Largest finite binary64 value.
MAX_F64 = float.fromhex("0x1.fffffffffffffp+1023")
#: Smallest positive normal binary64 value, and the double-double threshold below which the
#: registered double-word bounds are not stated: 2^-960, the lower end of REAL-DD-RANGE-MISMATCHES's
#: sweep and specification sentence (its cases near 2^-960 are quotients only); ADR-0015, "no
#: underflow", as amended 2026-12-22, stricter than the ADR's earlier "roughly 2^-969".
MIN_NORMAL = {"F64": 2.0**-1022, "DD": 2.0**-960}
DD_FLOOR_EXP = -960
#: Absolute error of one rounding that underflows: half the smallest subnormal binary64 (f64). For
#: double-double, an ASSUMPTION (not a registered row): four subnormal units 2^-1072 per double-word
#: operation. The crate's double-word product has five binary64 roundings that can underflow (the
#: product p, the FMA of two_prod, tl0, tl1 and cl2), each round to nearest, so within 2^-1075:
#: 2.5 units in all; four units is an upper bound with that margin.
UNDERFLOW_ABS = {"F64": mpf(2) ** -1075, "DD": mpf(2) ** -1072}

#: Registered lengths (ADR-0015 "Evidence"; ROADMAP 8.1).
RADIX2_K = {"F64": tuple(range(17)), "DD": tuple(range(13))}
BLUESTEIN_N = (3, 5, 6, 7, 12, 100, 1000, 1009, 1025, 4095)
LARGE_PRIME = {"F64": 65521, "DD": 4093}
#: The pytest subset.
SMALL_RADIX2_K = {"F64": tuple(range(7)), "DD": tuple(range(5))}
SMALL_BLUESTEIN_N = {"F64": (3, 5, 6, 7, 12, 100), "DD": (3, 5, 12)}

#: The signal families (ADR-0015 "Golden transforms").
SIGNALS = ("data", "impulse0", "impulse", "constant", "tone", "tone_off", "chirp", "cancel")
#: Sign patterns of the at-bound model (lower bounds: the patterns are sampled, not enumerated).
PATTERNS = ("plus", "minus", "alt", "r0", "r1", "r2")
#: The reviewer's G_n table (review of PR #91, numpy, two decimals): a cross-check only; the
#: registered value is this generator's.
REVIEW_G = {
    3: 2.08, 5: 2.45, 6: 2.31, 7: 2.04, 12: 2.21, 100: 2.16, 1000: 2.13,
    1009: 2.08, 1025: 2.03, 4093: 2.08, 4095: 2.04, 65521: 2.07,
}  # fmt: skip


def lengths(backend: str, small: bool = False) -> list[int]:
    """Return the registered (or pytest) lengths of a backend, radix-2 first."""
    ks = (SMALL_RADIX2_K if small else RADIX2_K)[backend]
    blu = SMALL_BLUESTEIN_N[backend] if small else (*BLUESTEIN_N, LARGE_PRIME[backend])
    return [1 << k for k in ks] + sorted(blu)


def is_pow2(n: int) -> bool:
    """Whether n is a power of two (n >= 1)."""
    return n >= 1 and n & (n - 1) == 0


def conv_len(n: int) -> int:
    """Bluestein's convolution length m: the smallest power of two with m >= 2n - 1."""
    m = 1
    while m < 2 * n - 1:
        m <<= 1
    return m


# --- binary floating point on integers -------------------------------------------------------


def rnd(m: int, e: int, p: int) -> BF:
    """Round m * 2**e to p bits, to nearest even."""
    if m == 0:
        return (0, 0)
    neg = m < 0
    a = -m if neg else m
    sh = a.bit_length() - p
    if sh <= 0:
        return (m, e)
    q, r = divmod(a, 1 << sh)
    half = 1 << (sh - 1)
    if r > half or (r == half and q & 1):
        q += 1
    return (-q if neg else q, e + sh)


def exact_add(a: BF, b: BF) -> BF:
    """Return a + b exactly."""
    if a[0] == 0:
        return b
    if b[0] == 0:
        return a
    e = min(a[1], b[1])
    return ((a[0] << (a[1] - e)) + (b[0] << (b[1] - e)), e)


def neg(a: BF) -> BF:
    """Return -a (exact; the sign of zero is not modelled in BF)."""
    return (-a[0], a[1])


def from_float(x: float) -> BF:
    """Return a finite float as an exact pair."""
    num, den = x.as_integer_ratio()
    return (num, 1 - den.bit_length())


def to_float(a: BF) -> float:
    """Return the nearest binary64 value (to nearest even), ignoring the exponent range."""
    m, e = rnd(a[0], a[1], 53)
    return math.ldexp(float(m), e)


def from_mpf(x: mpf, p: int) -> BF:
    """Return an mpmath value rounded to p bits."""
    if x == 0:
        return (0, 0)
    m, e = x.man_exp  # the magnitude's mantissa: the sign is separate
    return rnd(-int(m) if x < 0 else int(m), int(e), p)


def to_mpf(a: BF) -> mpf:
    """Return the pair as an mpmath value at the current precision (rounded once)."""
    return mpmath.ldexp(mpf(a[0]), a[1])


@dataclass
class Signs:
    """A stream of signs for the at-bound model (a sampled pattern; lower bounds)."""

    pattern: str
    label: str
    k: int = 0
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:  # noqa: D105
        seed = hashlib.sha256(f"fft:{self.label}:{self.pattern}".encode()).digest()
        self.rng = random.Random(int.from_bytes(seed[:8], "big"))  # noqa: S311 - not security

    def next(self) -> int:
        """Return the next sign."""
        self.k += 1
        if self.pattern == "plus":
            return 1
        if self.pattern == "minus":
            return -1
        if self.pattern == "alt":
            return 1 if self.k & 1 else -1
        return 1 if self.rng.getrandbits(1) else -1


#: Scale of the at-bound move: a bound b u^2 is applied as
#: ceil(b * 2^MOVE_BITS) / 2^(106 + MOVE_BITS).
MOVE_BITS = 20


@cache
def move_units(op: str) -> int:
    """Return the bound of ``op`` in units of 2^-(106 + MOVE_BITS), rounded up."""
    return math.ceil(dm.base_bounds()["DD"][op] * (1 << MOVE_BITS))


class BinArith:
    """Binary floating point at p bits on integer pairs (``"cr"`` or double-double ``"worst"``)."""

    def __init__(self, p: int, signs: Signs | None = None, floor_exp: int | None = None) -> None:
        self.p = p
        self.signs = signs
        self.ops = 0
        #: Results whose magnitude is nonzero and below 2^floor_exp (counted if set).
        self.floor_exp = floor_exp
        self.tiny = 0

    def check(self, v: BF) -> BF:
        """Count v if it is nonzero and below 2^floor_exp; return it."""
        if self.floor_exp is not None and v[0] and abs(v[0]).bit_length() + v[1] <= self.floor_exp:
            self.tiny += 1
        return v

    def _out(self, op: str, ex: BF) -> BF:
        self.ops += 1
        if self.signs is None or ex[0] == 0:
            return self.check(rnd(ex[0], ex[1], self.p))
        g = 106 + MOVE_BITS
        moved = ex[0] * ((1 << g) + self.signs.next() * move_units(op))
        return self.check(rnd(moved, ex[1] - g, self.p))

    def add(self, a: BF, b: BF) -> BF:  # noqa: D102
        return self._out("add", exact_add(a, b))

    def sub(self, a: BF, b: BF) -> BF:  # noqa: D102
        return self._out("sub", exact_add(a, neg(b)))

    def mul(self, a: BF, b: BF) -> BF:  # noqa: D102
        return self._out("mul", (a[0] * b[0], a[1] + b[1]))

    def div_int(self, num: int, den: int) -> BF:
        """num/den (exact integers) rounded, moved by REAL-DD-DIV-REL-ERR in ``"worst"``."""
        if num == 0:
            return (0, 0)
        g = self.p + 64 + den.bit_length()
        q = (num << g) // den
        exact_div = (num << g) % den == 0
        if exact_div:
            return rnd(q, -g, self.p)
        # Sticky bit: q is truncated; q | 1 keeps the rounding direction for p << g.
        ex = (q | 1, -g)
        if self.signs is None:
            return rnd(ex[0], ex[1], self.p)
        self.ops += 1
        gg = 106 + MOVE_BITS
        moved = ex[0] * ((1 << gg) + self.signs.next() * move_units("div"))
        return rnd(moved, ex[1] - gg, self.p)


# --- signals ----------------------------------------------------------------------------------


def seed_of(label: str) -> int:
    """Seed of a label: the first 8 bytes of SHA-256("fft:<label>")."""
    return int.from_bytes(hashlib.sha256(f"fft:{label}".encode()).digest()[:8], "big")


def _unit_exact(num: int, den: int) -> tuple[mpf, mpf]:
    """Cos and sin of 2 pi num/den at TRIG_BITS (reduced exactly: exact 0 and +-1 where due)."""
    c, ms = unit_exact(8 * (num % den), den, TRIG_BITS)
    with mp.workprec(TRIG_BITS):
        return to_mpf(c), -to_mpf(ms)


def signal(name: str, n: int, backend: str) -> list[CF]:
    """Return the exactly representable input of a signal (rounded to the backend's bits).

    * ``data``: seeded uniform complex values in [-1, 1), every bit random;
    * ``impulse0``, ``impulse``: 1 at index 0, and at index n // 3 (1 for n < 3);
    * ``constant``: 3/4 - i/2 everywhere;
    * ``tone``: exp(2 pi i k0 j/n), k0 = max(1, n // 5) (on grid);
    * ``tone_off``: exp(2 pi i (k0 + 3/8) j/n) (off grid);
    * ``chirp``: exp(+pi i j^2/n), the conjugate chirp (Bluestein's worst case for growth);
    * ``cancel``: 1 + 2^-20 exp(2 pi i k0 j/n), a large constant plus a small tone.
    """
    p = 53 if backend == "F64" else DD_BITS
    k0 = max(1, n // 5)
    out: list[CF] = []
    if name == "data":
        rng = random.Random(seed_of(f"data:{n}:{backend}"))  # noqa: S311
        for _ in range(n):
            re_m = rng.getrandbits(p + 1) - (1 << p)
            im_m = rng.getrandbits(p + 1) - (1 << p)
            out.append((rnd(re_m, -p, p), rnd(im_m, -p, p)))
        return out
    one: BF = (1, 0)
    zero: BF = (0, 0)
    if name in ("impulse0", "impulse"):
        j0 = 0 if name == "impulse0" else (n // 3 if n >= 3 else (1 if n > 1 else 0))
        return [(one if j == j0 else zero, zero) for j in range(n)]
    if name == "constant":
        return [((3, -2), (-1, -1)) for _ in range(n)]
    for j in range(n):
        if name == "tone":
            c, s = _unit_exact(k0 * j, n)
        elif name == "tone_off":
            c, s = _unit_exact((8 * k0 + 3) * j, 8 * n)
        elif name == "chirp":
            c, s = _unit_exact(j * j, 2 * n)
        elif name == "cancel":
            c, s = _unit_exact(k0 * j, n)
            with mp.workprec(TRIG_BITS):
                c, s = 1 + c * mpf(2) ** -20, s * mpf(2) ** -20
        else:
            raise ValueError(f"unknown signal {name}")
        out.append((from_mpf(c, p), from_mpf(s, p)))
    return out


# --- twiddles and chirps (ADR-0015 "Chirp generation", "Twiddle factors") -----------------------


def octant(s: int, den: int) -> tuple[int, int]:
    """Return the octant q and p' of the angle (pi/4) s/den, theta = (pi/4) p'/den."""
    q, p = divmod(s, den)
    return q, (p if q % 2 == 0 else den - p)


def _from_octant(q: int, sin_t: BF, cos_t: BF) -> tuple[BF, BF]:
    """Return (cos phi, sin phi), phi in octant q, from sin and cos of theta (exact symmetries)."""
    s, c = sin_t, cos_t
    table: dict[int, tuple[BF, BF]] = {
        0: (c, s),
        1: (s, c),
        2: (neg(s), c),
        3: (neg(c), s),
        4: (neg(c), neg(s)),
        5: (neg(s), neg(c)),
        6: (s, neg(c)),
        7: (c, neg(s)),
    }
    return table[q]


#: The crate's ``DoubleDouble::PI`` (crates/ferro-fidelity-real/src/dd.rs): hi = binary64 pi, lo as
#: written there; its value is pi + 2.99e-33 (above pi), not pi rounded to 106 bits.
PI_DD_WORDS = (math.pi, float("1.2246467991473532e-16"))
#: The first word of the crate's three-word pi/2 (``FRAC_PI_2_3[0]``), the Cody-Waite divisor of
#: ``sin_cos``'s reduction index k = round(x.hi / FRAC_PI_2_3[0]) (round half away from zero).
FRAC_PI_2_HI = math.pi / 2


def sqrt_half_words() -> tuple[float, float]:
    """Return sqrt(1/2) as double words (hi = RN53, lo = RN53 of the rest), at 400 bits.

    The plan's sine and cosine at theta = pi/4 (p' = den), special-cased because
    ``sin_cos(pi_DD/4)`` reduces with k = 1, outside REAL-DD-SIN-SMALL-REL-ERR's domain (ADR-0015
    amendment 2026-12-22, F-3).
    """
    with mp.workprec(400):
        exact = mpmath.sqrt(mpf(1) / 2)
        hi = float(exact)
        lo = float(exact - mpf(hi))
    return hi, lo


@cache
def _pi_dd() -> BF:
    return exact_add(from_float(PI_DD_WORDS[0]), from_float(PI_DD_WORDS[1]))


@cache
def _sqrt_half_dd() -> BF:
    hi, lo = sqrt_half_words()
    return exact_add(from_float(hi), from_float(lo))


def round_half_away(x: float) -> float:
    """Rust's ``f64::round``: to the nearest integer, ties away from zero."""
    return math.copysign(math.floor(abs(x) + 0.5), x)


def _sincos_bits(theta: BF, bits: int) -> tuple[mpf, mpf]:
    with mp.workprec(TRIG_BITS):
        t = to_mpf(theta)
        return mpmath.sin(t), mpmath.cos(t)


def unit_dd(s: int, den: int, signs: Signs | None) -> tuple[BF, BF]:
    """e^(-i phi), phi = (pi/4) s/den, as ADR-0015 generates it in double-double (106 bits).

    theta = pi_DD x (p'/(4 den)) (a double-double division of exact integers and a product), then
    ``sin_cos(theta)``, ``"cr"`` (signs None: each rounded to 106 bits) or moved by its bound.
    p' = 0 gives (0, 1) exactly (finding F-1 of ROADMAP 8.1: the crate must make it exact), and
    p' = den (theta = pi/4) gives sin = cos = the correctly rounded sqrt(1/2) (F-3, amendment of
    2026-12-22), never sin_cos(pi_DD/4).
    """
    q, pp = octant(s, den)
    if pp == 0:
        st: BF = (0, 0)
        ct: BF = (1, 0)
    elif pp == den:
        st = ct = _sqrt_half_dd()
    else:
        A = BinArith(DD_BITS, signs)
        quo = A.div_int(pp, 4 * den)
        theta = A.mul(_pi_dd(), quo)
        sn, cs = _sincos_bits(theta, TRIG_BITS)
        if signs is not None:
            small = dm.base_bounds()["DD"]["sin_small"]
            cab = dm.base_bounds()["DD"]["cos"]
            with mp.workprec(TRIG_BITS):
                sn = sn * (1 + signs.next() * small * UNIT["DD"])
                cs = cs + signs.next() * cab * UNIT["DD"]
        st, ct = from_mpf(sn, DD_BITS), from_mpf(cs, DD_BITS)
    cphi, sphi = _from_octant(q, st, ct)
    return cphi, neg(sphi)


def unit_exact(s: int, den: int, p: int) -> tuple[BF, BF]:
    """e^(-i (pi/4) s/den) correctly rounded to p bits (exact octant reduction: exact 0 and 1)."""
    q, pp = octant(s, den)
    with mp.workprec(TRIG_BITS):
        theta = mpmath.pi / 4 * mpf(pp) / den
        st = from_mpf(mpmath.sin(theta), p) if pp else (0, 0)
        ct = from_mpf(mpmath.cos(theta), p) if pp else (1, 0)
    cphi, sphi = _from_octant(q, st, ct)
    return cphi, neg(sphi)


def convert(v: BF, backend: str) -> BF:
    """``from_parts`` of a double-double value: rounded once to 53 bits in f64, unchanged in DD."""
    return rnd(v[0], v[1], 53) if backend == "F64" else v


@dataclass
class Plan:
    """A plan as the crate builds it (or the reference's, with ``backend="REF"``)."""

    n: int
    backend: str
    tw: list[tuple[BF, BF]]
    chirp: list[tuple[BF, BF]]
    big_b: list[tuple[BF, BF]]
    b_dd_ops: int = 0

    @property
    def m(self) -> int:
        """The transform length of the twiddle table (n, or Bluestein's m)."""
        return self.n if is_pow2(self.n) else conv_len(self.n)


def twiddle_s(k: int, length: int) -> tuple[int, int]:
    """(s, den) of the twiddle e^(-2 pi i k/L): phi = (pi/4) (8k)/L."""
    return 8 * k, length


def chirp_s(j: int, n: int) -> tuple[int, int]:
    """(s, den) of the chirp e^(-pi i j^2/n): r = j^2 mod 2n (exact), phi = (pi/4) (4r)/n."""
    r = (j * j) % (2 * n)
    return 4 * r, n


def make_plan(n: int, backend: str, signs: Signs | None = None) -> Plan:
    """Return the plan of length n (backend ``"F64"``, ``"DD"``, or ``"REF"`` at REF_BITS)."""
    length = n if is_pow2(n) else conv_len(n)
    if backend == "REF":
        tw = [unit_exact(*twiddle_s(k, length), REF_BITS) for k in range(length // 2)]
    else:
        tw = [_conv2(unit_dd(*twiddle_s(k, length), signs), backend) for k in range(length // 2)]
    if is_pow2(n):
        return Plan(n, backend, tw, [], [])
    if backend == "REF":
        chirp = [unit_exact(*chirp_s(j, n), REF_BITS) for j in range(n)]
        b = _conj_chirp_seq(chirp, length)
        A = BinArith(REF_BITS)
        tw_b = tw
    else:
        chirp_dd = [unit_dd(*chirp_s(j, n), signs) for j in range(n)]
        chirp = [_conv2(c, backend) for c in chirp_dd]
        b = _conj_chirp_seq(chirp_dd, length)
        A = BinArith(DD_BITS, signs)
        # The double-double plan reuses its twiddles; an f64 plan needs B's double-double ones.
        tw_b = tw if backend == "DD" else [
            unit_dd(*twiddle_s(k, length), signs) for k in range(length // 2)
        ]  # fmt: skip
    re = [x[0] for x in b]
    im = [x[1] for x in b]
    radix2_bin(re, im, tw_b, A)
    big_b = [_conv2((re[k], im[k]), backend) for k in range(length)]
    return Plan(n, backend, tw, chirp, big_b, A.ops)


def _conv2(v: tuple[BF, BF], backend: str) -> tuple[BF, BF]:
    if backend in ("REF", "DD"):
        return v
    return convert(v[0], backend), convert(v[1], backend)


def _conj_chirp_seq(chirp: Sequence[tuple[BF, BF]], m: int) -> list[tuple[BF, BF]]:
    n = len(chirp)
    zero: BF = (0, 0)
    b: list[tuple[BF, BF]] = [(zero, zero)] * m
    for j in range(n):
        cj = (chirp[j][0], neg(chirp[j][1]))
        b[j] = cj
        if j:
            b[m - j] = cj
    return b


# --- the transforms in ADR-0015's order ---------------------------------------------------------


def bitrev(re: list[object], im: list[object]) -> None:
    """Apply the bit-reversal permutation (swaps only)."""
    n = len(re)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]


def radix2_bin(re: list[BF], im: list[BF], tw: Sequence[tuple[BF, BF]], A: BinArith) -> None:
    """In-place radix-2 DIT on integer pairs; ``tw`` holds the twiddles of len(tw)*2 points."""
    n = len(re)
    bitrev(re, im)  # type: ignore[arg-type]
    ntab = 2 * len(tw)
    length = 2
    add, sub, mul = A.add, A.sub, A.mul
    while length <= n:
        half = length >> 1
        stride = ntab // length
        for st in range(0, n, length):
            for k in range(half):
                wr, wi = tw[k * stride]
                a = st + k
                b = a + half
                br, bi = re[b], im[b]
                tr = sub(mul(wr, br), mul(wi, bi))
                ti = add(mul(wr, bi), mul(wi, br))
                ar, ai = re[a], im[a]
                re[a] = add(ar, tr)
                im[a] = add(ai, ti)
                re[b] = sub(ar, tr)
                im[b] = sub(ai, ti)
        length <<= 1


def radix2_f64(
    re: list[float],
    im: list[float],
    twr: list[float],
    twi: list[float],
    cmul: CMul | None = None,
) -> None:
    """In-place radix-2 DIT on binary64: the exact replay of ADR-0015's order (no FMA).

    Every complex product goes through ``cmul`` (default :func:`_cmul_f64`), the single product
    site of the f64 replay.
    """
    mul = _cmul_f64 if cmul is None else cmul
    n = len(re)
    bitrev(re, im)  # type: ignore[arg-type]
    ntab = 2 * len(twr)
    length = 2
    while length <= n:
        half = length >> 1
        stride = ntab // length
        for st in range(0, n, length):
            for k in range(half):
                wr = twr[k * stride]
                wi = twi[k * stride]
                a = st + k
                b = a + half
                tr, ti = mul(wr, wi, re[b], im[b])
                ar = re[a]
                ai = im[a]
                re[a] = ar + tr
                im[a] = ai + ti
                re[b] = ar - tr
                im[b] = ai - ti
        length <<= 1


def _cmul_f64(wr: float, wi: float, br: float, bi: float) -> tuple[float, float]:
    """Return w b as ADR-0015 fixes it: (wr br - wi bi, wr bi + wi br), each product rounded."""
    return wr * br - wi * bi, wr * bi + wi * br


def _cmul_bin(A: BinArith, w: tuple[BF, BF], b: tuple[BF, BF]) -> tuple[BF, BF]:
    wr, wi = w
    br, bi = b
    return A.sub(A.mul(wr, br), A.mul(wi, bi)), A.add(A.mul(wr, bi), A.mul(wi, br))


def scale2(a: BF, k: int) -> BF:
    """Return a * 2^-k, exact (the exponent range is unbounded in the model)."""
    return (a[0], a[1] - k)


def forward_f64(
    x: Sequence[tuple[float, float]],
    plan: Plan,
    cmul: CMul | None = None,
    tiny: list[int] | None = None,
) -> list[tuple[float, float]]:
    """Return the f64 forward transform (both algorithms) in ADR-0015's order.

    ``cmul`` replaces the product site (default :func:`_cmul_f64`); ``tiny`` (one counter)
    counts nonzero results of the exact 2^-log2(m) scale below the normal range.
    """
    mul = _cmul_f64 if cmul is None else cmul
    n = plan.n
    twr = [to_float(w[0]) for w in plan.tw]
    twi = [to_float(w[1]) for w in plan.tw]
    if is_pow2(n):
        re = [v[0] for v in x]
        im = [v[1] for v in x]
        radix2_f64(re, im, twr, twi, mul)
        return list(zip(re, im, strict=True))
    m = plan.m
    ch = [(to_float(c[0]), to_float(c[1])) for c in plan.chirp]
    bb = [(to_float(c[0]), to_float(c[1])) for c in plan.big_b]
    re = [0.0] * m
    im = [0.0] * m
    for j in range(n):
        re[j], im[j] = mul(ch[j][0], ch[j][1], x[j][0], x[j][1])
    radix2_f64(re, im, twr, twi, mul)
    for k in range(m):
        re[k], im[k] = mul(bb[k][0], bb[k][1], re[k], im[k])
    im = [-v for v in im]
    radix2_f64(re, im, twr, twi, mul)
    lg = m.bit_length() - 1
    sc = 2.0**-lg
    out = []
    for k in range(n):
        yr, yi = re[k] * sc, -im[k] * sc
        if tiny is not None:
            for v in (yr, yi):
                if v != 0 and abs(v) < MIN_NORMAL["F64"]:
                    tiny[0] += 1
        out.append(mul(ch[k][0], ch[k][1], yr, yi))
    return out


def inverse_f64(x: Sequence[tuple[float, float]], plan: Plan) -> list[tuple[float, float]]:
    """conj(forward(conj X)) scaled by 1/n (exact 2^-k, else r = from_parts(1/n) and a product)."""
    n = plan.n
    y = forward_f64([(a, -b) for a, b in x], plan)
    if is_pow2(n):
        sc = 2.0 ** -(n.bit_length() - 1)
        return [(a * sc, -b * sc) for a, b in y]
    r = to_float(BinArith(DD_BITS).div_int(1, n))
    return [(a * r, -b * r) for a, b in y]


def forward_bin(x: Sequence[tuple[BF, BF]], plan: Plan, A: BinArith) -> list[tuple[BF, BF]]:
    """Return the forward transform on integer pairs (double-double model or reference)."""
    n = plan.n
    if is_pow2(n):
        re = [v[0] for v in x]
        im = [v[1] for v in x]
        radix2_bin(re, im, plan.tw, A)
        return list(zip(re, im, strict=True))
    m = plan.m
    zero: BF = (0, 0)
    re = [zero] * m
    im = [zero] * m
    for j in range(n):
        re[j], im[j] = _cmul_bin(A, plan.chirp[j], x[j])
    radix2_bin(re, im, plan.tw, A)
    for k in range(m):
        re[k], im[k] = _cmul_bin(A, plan.big_b[k], (re[k], im[k]))
    im = [neg(v) for v in im]
    radix2_bin(re, im, plan.tw, A)
    lg = m.bit_length() - 1
    return [
        _cmul_bin(A, plan.chirp[k], (A.check(scale2(re[k], lg)), A.check(scale2(neg(im[k]), lg))))
        for k in range(n)
    ]


def inverse_bin(x: Sequence[tuple[BF, BF]], plan: Plan, A: BinArith) -> list[tuple[BF, BF]]:
    """conj(forward(conj X)) scaled by 1/n on integer pairs."""
    n = plan.n
    y = forward_bin([(a, neg(b)) for a, b in x], plan, A)
    if is_pow2(n):
        lg = n.bit_length() - 1
        return [(scale2(a, lg), scale2(neg(b), lg)) for a, b in y]
    r = A.div_int(1, n)
    return [(A.mul(a, r), A.mul(neg(b), r)) for a, b in y]


# --- reference and cross-check ------------------------------------------------------------------


@cache
def ref_plan(n: int) -> Plan:
    """Return the reference plan (REF_BITS twiddles and chirps, B at REF_BITS)."""
    return make_plan(n, "REF")


def reference(x: Sequence[tuple[BF, BF]], n: int) -> list[tuple[BF, BF]]:
    """Return the DFT of x at REF_BITS (error bounded by :func:`reference_bound`)."""
    return forward_bin(x, ref_plan(n), BinArith(REF_BITS))


def direct_dft(x: Sequence[tuple[BF, BF]], k: int) -> tuple[mpf, mpf]:
    """X_k by direct summation at DIRECT_BITS (angles jk mod n reduced exactly in integers)."""
    n = len(x)
    with mp.workprec(DIRECT_BITS):
        sr = mpf(0)
        si = mpf(0)
        for j, (a, b) in enumerate(x):
            if a[0] == 0 and b[0] == 0:
                continue
            c, s = _unit_exact((j * k) % n, n)
            ar, ai = to_mpf(a), to_mpf(b)
            sr += ar * c + ai * s
            si += ai * c - ar * s
        return sr, si


# --- measures -----------------------------------------------------------------------------------


def rel2(got: Sequence[tuple[BF, BF]], ref: Sequence[tuple[BF, BF]]) -> mpf:
    """Relative 2-norm error of got against ref (0 if both are zero)."""
    with mp.workprec(80):
        num = mpf(0)
        den = mpf(0)
        for (gr, gi), (rr, ri) in zip(got, ref, strict=True):
            dr = to_mpf(exact_add(gr, neg(rr)))
            di = to_mpf(exact_add(gi, neg(ri)))
            num += dr * dr + di * di
            vr, vi = to_mpf(rr), to_mpf(ri)
            den += vr * vr + vi * vi
        if den == 0:
            return mpf(0) if num == 0 else mpf("inf")
        return mpmath.sqrt(num / den)


def f64_pairs(v: Sequence[tuple[float, float]]) -> list[tuple[BF, BF]]:
    """f64 complex values as exact pairs (non-finite values raise)."""
    return [(from_float(a), from_float(b)) for a, b in v]


def bf_to_f64(v: Sequence[tuple[BF, BF]]) -> list[tuple[float, float]]:
    """Exactly representable pairs as floats."""
    return [(to_float(a), to_float(b)) for a, b in v]


# --- plan measures: mu, beta, G_n, input limit --------------------------------------------------


def mu_measured(n: int, backend: str, signs: Signs | None = None) -> tuple[mpf, mpf]:
    """Largest complex relative error of the twiddles and of the chirps of a backend's plan."""
    plan = make_plan(n, backend, signs)
    length = plan.m
    with mp.workprec(TRIG_BITS):
        tw = max(
            (_cerr(plan.tw[k], unit_exact(*twiddle_s(k, length), REF_BITS))
             for k in range(length // 2)),
            default=mpf(0),
        )  # fmt: skip
        ch = max(
            (
                _cerr(plan.chirp[j], unit_exact(*chirp_s(j, n), REF_BITS))
                for j in range(len(plan.chirp))
            ),
            default=mpf(0),
        )
    return tw, ch


def _cerr(a: tuple[BF, BF], b: tuple[BF, BF]) -> mpf:
    dr = to_mpf(exact_add(a[0], neg(b[0])))
    di = to_mpf(exact_add(a[1], neg(b[1])))
    return mpmath.sqrt(dr * dr + di * di)


def g_n(n: int) -> mpf:
    """G_n = ||B||_inf / sqrt(n) of the exact B (reference plan)."""
    plan = ref_plan(n)
    with mp.workprec(REF_BITS):
        big = max(mpmath.sqrt(to_mpf(r) ** 2 + to_mpf(i) ** 2) for r, i in plan.big_b)
        return big / mpmath.sqrt(n)


def beta_measured(plan: Plan) -> mpf:
    """Beta of a plan: max_k |B^_k - B_k| / ||B||_inf against the reference B."""
    ref = ref_plan(plan.n).big_b
    with mp.workprec(REF_BITS):
        big = max(mpmath.sqrt(to_mpf(r) ** 2 + to_mpf(i) ** 2) for r, i in ref)
        err = max(_cerr(a, b) for a, b in zip(plan.big_b, ref, strict=True))
        return err / big


def input_limit(plan: Plan, beta: mpf) -> tuple[mpf, float]:
    """ADR-0015's no-overflow limit on ||x||_inf, exact and as binary64 rounded down.

    Radix-2: MAX/(2n). Bluestein: MAX/(2 sqrt2 G^_n (1 + beta) m n), G^_n from the plan's own B^.
    """
    n = plan.n
    with mp.workprec(200):
        if is_pow2(n):
            lim = mpf(MAX_F64) / (2 * n)
        else:
            gh = max(mpmath.sqrt(to_mpf(r) ** 2 + to_mpf(i) ** 2) for r, i in plan.big_b)
            gh = gh / mpmath.sqrt(n)
            lim = mpf(MAX_F64) / (2 * mpmath.sqrt(2) * gh * (1 + beta) * plan.m * n)
        down = float(lim)
        if mpf(down) > lim:
            down = math.nextafter(down, 0.0)
    return lim, down


# --- bounds (ADR-0015 "Error bounds") ------------------------------------------------------------


@dataclass(frozen=True)
class Constants:
    """The constants of the bounds for a backend (double-double ones derived from the rows)."""

    u: mpf
    mu: mpf
    sigma: mpf

    def gamma(self, k: int) -> mpf:
        """gamma_k = k u/(1 - k u)."""
        return k * self.u / (1 - k * self.u)

    @property
    def eta(self) -> mpf:
        """Eta = mu + gamma_4 (sqrt2 + mu)."""
        return self.mu + self.gamma(4) * (mpmath.sqrt(2) + self.mu)

    @property
    def kappa(self) -> mpf:
        """Kappa = mu (1 + sqrt2 gamma_2) + sqrt2 gamma_2 (one product by a computed chirp)."""
        g2 = mpmath.sqrt(2) * self.gamma(2)
        return self.mu * (1 + g2) + g2


def mu_dd_bound() -> mpf:
    """Double-double twiddle and chirp error (complex, relative; |w| = 1), from the rows.

    theta's error: pi_DD within 2^-106 relative, the division and the product within their rows
    (REAL-DD-DIV-REL-ERR, REAL-DD-MUL-REL-ERR), so |dtheta| <= ((1 + U)(1 + d U)(1 + m U) - 1) pi/4;
    sin within REAL-DD-SIN-SMALL-REL-ERR (relative, |sin| <= 1), cos within REAL-DD-COS-ABS-ERR.
    """
    b = dm.base_bounds()["DD"]
    U = UNIT["DD"]
    with mp.workprec(200):
        dth = ((1 + U) * (1 + b["div"] * U) * (1 + b["mul"] * U) - 1) * mpmath.pi / 4
        es = b["sin_small"] * U + dth
        ec = b["cos"] * U + dth
        return mpmath.sqrt(es * es + ec * ec)


def constants(backend: str) -> Constants:
    """u, mu and sigma of a backend (double-double: derived from the rows, ADR-0015 F-6).

    f64: u = 2^-53; mu = u (1 + mu_DD) + mu_DD (each component the double-double value rounded
    once); sigma = (1 + u)(1 + r) - 1 with r = u (1 + d U) + d U the error of r = from_parts(1/n)
    (the double-double quotient within REAL-DD-DIV-REL-ERR, rounded once) and one product. Double-
    double: u = the largest of REAL-DD-ADD/SUB/MUL-REL-ERR times 2^-106 (each real operation of the
    standard model within it, so Higham's gamma_k and the sqrt2 gamma_2 of a complex product hold
    with this u; the rows hold for normalised double words with |exponent| <= 60 and, by
    REAL-DD-RANGE-MISMATCHES's sweep and specification sentence, for exact results in [2^-960,
    (1 - 2^-50) MAX], whose cases near 2^-960 are quotients only); mu =
    :func:`mu_dd_bound`; sigma = (1 + d U)(1 + m U) - 1 (1/n by the division row, the product by
    the multiplication row).
    """
    b = dm.base_bounds()["DD"]
    U = UNIT["DD"]
    with mp.workprec(200):
        mdd = mu_dd_bound()
        if backend == "F64":
            u = UNIT["F64"]
            r = u * (1 + b["div"] * U) + b["div"] * U
            return Constants(u, u * (1 + mdd) + mdd, (1 + u) * (1 + r) - 1)
        u = max(b["add"], b["sub"], b["mul"]) * U
        sig = (1 + b["div"] * U) * (1 + b["mul"] * U) - 1
        return Constants(u, mdd, sig)


def eps2(n: int, c: Constants) -> mpf:
    """Higham 2002, Theorem 24.2: log2 n eta/(1 - log2 n eta) (0 for n = 1)."""
    lg = n.bit_length() - 1
    with mp.workprec(200):
        t = lg * c.eta
        if t >= 1:
            return mpf("inf")
        return t / (1 - t)


def beta_bound(n: int, backend: str) -> mpf:
    """Return a bound on beta: B by double-double radix-2 on chirps within mu_DD, converted.

    |B^ - B|_inf <= ||B^ - B||_2 <= eps2_DD(m) sqrt(m) ||B||_inf + sqrt(2n - 1) mu_DD ||B||_inf
    (||b||_1 <= (2n - 1), ||B||_inf >= sqrt(2n - 1)); f64 adds one rounding (u (1 + beta_DD)).
    """
    m = conv_len(n)
    cdd = constants("DD")
    with mp.workprec(200):
        bdd = eps2(m, cdd) * mpmath.sqrt(m) * (1 + cdd.mu) + mpmath.sqrt(2 * n - 1) * cdd.mu
        if backend == "F64":
            u = UNIT["F64"]
            return u * (1 + bdd) + bdd
        return bdd


def eps_bluestein(n: int, c: Constants, g: mpf, beta: mpf) -> mpf:
    """ADR-0015's Bluestein bound with every product kept (first order equal to the ADR's).

    e3 = kappa + e2 (1 + kappa) + (beta + sqrt2 g2 (1 + beta)) (1 + kappa)(1 + e2);
    e4 = e3 + e2 (1 + e3); eps_B = G_n (1 + kappa) e4 + kappa, e2 = eps2(m).
    """
    m = conv_len(n)
    with mp.workprec(200):
        e2 = eps2(m, c)
        k = c.kappa
        g2 = mpmath.sqrt(2) * c.gamma(2)
        e3 = k + e2 * (1 + k) + (beta + g2 * (1 + beta)) * (1 + k) * (1 + e2)
        e4 = e3 + e2 * (1 + e3)
        return g * (1 + k) * e4 + k


def first_order_bluestein(n: int, c: Constants, g: mpf, beta: mpf) -> mpf:
    """ADR-0015's first-order form G_n (kappa + 2 eps2(m) + sqrt2 gamma_2 + beta) + kappa."""
    m = conv_len(n)
    with mp.workprec(200):
        return g * (c.kappa + 2 * eps2(m, c) + mpmath.sqrt(2) * c.gamma(2) + beta) + c.kappa


@dataclass(frozen=True)
class Bounds:
    """The stated bounds of one backend and length."""

    forward: mpf
    inverse: mpf
    roundtrip: mpf


def bounds(n: int, backend: str) -> Bounds:
    """Forward, inverse and round-trip bounds (relative 2-norm) of a backend and length."""
    c = constants(backend)
    with mp.workprec(200):
        if is_pow2(n):
            f = eps2(n, c)
            i = f
        else:
            g = g_n_upper(n)
            f = eps_bluestein(n, c, g, beta_bound(n, backend))
            i = (1 + f) * (1 + c.sigma) - 1
        return Bounds(f, i, f + i * (1 + f))


@cache
def g_n_upper(n: int) -> mpf:
    """G_n rounded up to 12 significant digits (the value the bound uses)."""
    with mp.workprec(200):
        g = g_n(n)
        return mpmath.ceil(g * mpf(10) ** 11) / mpf(10) ** 11


def reference_bound(n: int) -> mpf:
    """Bound on the reference's relative 2-norm error (u = 2^-REF_BITS, correctly rounded plans)."""
    u = mpf(2) ** -REF_BITS
    c = Constants(u, u, 2 * u)
    with mp.workprec(200):
        if is_pow2(n):
            return eps2(n, c)
        return eps_bluestein(n, c, g_n_upper(n), 2 * u)


# --- model runs ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """One model run: largest errors over the signals of a backend, length and mode."""

    backend: str
    n: int
    mode: str
    forward: mpf
    roundtrip: mpf
    worst_signal: str


@cache
def cached_signal(name: str, n: int, backend: str) -> tuple[tuple[BF, BF], ...]:
    """:func:`signal`, cached per process."""
    return tuple(signal(name, n, backend))


@cache
def cached_reference(name: str, n: int, backend: str) -> tuple[tuple[BF, BF], ...]:
    """Return the reference DFT of a signal, cached per process."""
    return tuple(reference(cached_signal(name, n, backend), n))


def model_run(n: int, backend: str, mode: str, sigs: Sequence[str] = SIGNALS) -> Run:
    """Run the model (``mode`` = ``"cr"`` or a pattern of :data:`PATTERNS`) over the signals."""
    label = f"{backend}:{n}"
    plan_signs = None if mode == "cr" else Signs(mode, label + ":plan")
    plan = make_plan(n, backend, plan_signs)
    worst_f = mpf(0)
    worst_r = mpf(0)
    worst_s = ""
    for name in sigs:
        x = cached_signal(name, n, backend)
        ref = cached_reference(name, n, backend)
        if backend == "F64":
            xf = bf_to_f64(x)
            y = forward_f64(xf, plan)
            z = inverse_f64(y, plan)
            ef = rel2(f64_pairs(y), ref)
            er = rel2(f64_pairs(z), x)
        else:
            signs = None if mode == "cr" else Signs(mode, f"{label}:{name}")
            A = BinArith(DD_BITS, signs)
            y2 = forward_bin(x, plan, A)
            z2 = inverse_bin(y2, plan, A)
            ef = rel2(y2, ref)
            er = rel2(z2, x)
        if ef > worst_f:
            worst_f, worst_s = ef, name
        worst_r = max(worst_r, er)
    return Run(backend, n, mode, worst_f, worst_r, worst_s)


def target(model_value: mpf) -> mpf:
    """4 x the model's value rounded up to two significant digits (ADR-0012/0013 convention)."""
    with mp.workprec(80):
        if model_value == 0:
            return mpf(0)
        e = int(mpmath.floor(mpmath.log10(4 * model_value))) - 1
        q = mpf(10) ** e
        return mpmath.ceil(4 * model_value / q) * q


def overflow_edge(n: int) -> tuple[bool, int]:
    """f64 replay at the no-overflow edge: (finite at the limit, smallest k with overflow at 2^k s).

    Radix-2: a constant input s = MAX/(2n). Bluestein: x_j = s conj(c_j), the worst case of
    ADR-0015, with s = the plan's ``input_limit`` rounded down. k is searched in [1, 64] (65 if no
    overflow below 2^64 s).
    """
    plan = make_plan(n, "F64")
    if is_pow2(n):
        s = MAX_F64 / (2 * n)
        base = [(1.0, 0.0)] * n
    else:
        _, s = input_limit(plan, beta_measured(plan))
        base = [(to_float(c[0]), -to_float(c[1])) for c in plan.chirp]

    def finite(scale: float) -> bool:
        if not math.isfinite(scale):
            return False
        y = forward_f64([(scale * a, scale * b) for a, b in base], plan)
        return all(math.isfinite(a) and math.isfinite(b) for a, b in y)

    if not finite(s):
        return False, 0
    lo, hi = 0, 65
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if finite(s * 2.0**mid):
            lo = mid
        else:
            hi = mid
    return True, hi


def tiny_products_f64(n: int, name: str) -> int:
    """Count the products and scaled values below the normal range in the f64 replay of a signal.

    Every complex product of every step (chirp products, both length-m transforms, the pointwise
    product and the final chirp product) and the exact 2^-log2(m) scale are watched.
    """
    plan = make_plan(n, "F64")
    x = bf_to_f64(list(cached_signal(name, n, "F64")))
    count = [0]

    def watch(wr: float, wi: float, br: float, bi: float) -> tuple[float, float]:
        for p in (wr * br, wi * bi, wr * bi, wi * br):
            if p != 0 and abs(p) < MIN_NORMAL["F64"]:
                count[0] += 1
        return _cmul_f64(wr, wi, br, bi)

    forward_f64(x, plan, watch, count)
    return count[0]


def tiny_results_dd(n: int, name: str) -> int:
    """Count double-double model results below 2^-960 (nonzero) for one signal, forward."""
    plan = make_plan(n, "DD")
    A = BinArith(DD_BITS, floor_exp=DD_FLOOR_EXP)
    forward_bin(cached_signal(name, n, "DD"), plan, A)
    return A.tiny


def tau(n: int, backend: str, g: mpf | None = None) -> mpf:
    """Absolute 2-norm error term of the no-underflow hypothesis (ADR-0015 amendment 2026-12-22).

    Each rounding that underflows adds an absolute error of at most e0 = :data:`UNDERFLOW_ABS`
    (additions and subtractions with a subnormal result are exact). A complex product forms two
    products per real part, so it adds at most 2 sqrt2 e0 in modulus.

    * Radix-2: stage s has n/2 products, an error vector of 2-norm <= 2 sqrt2 e0 sqrt(n/2); the
      remaining stages are butterflies of 2-norm sqrt2 each, so it grows by at most sqrt(n) to the
      output: tau_2(n) = log2 n * sqrt(n) * 2 sqrt2 e0 sqrt(n/2) = 2 log2(n) n e0.
    * Bluestein (G = G_n, m): step 1 (n chirp products) 2 sqrt2 e0 sqrt(n), carried by DFT_m
      (sqrt m), B (<= G sqrt n), the inverse DFT_m (sqrt m) and 1/m: 2 sqrt2 G n e0; step 2
      tau_2(m) carried by B, the inverse and 1/m: tau_2(m) G sqrt(n/m); step 3 (m products)
      2 sqrt2 e0 sqrt(m), carried by the inverse and 1/m: 2 sqrt2 e0; step 4 tau_2(m)/m, and the
      scale 2^-log2 m (n outputs): sqrt(2n) e0; step 5 (n chirp products): 2 sqrt2 e0 sqrt(n).

    First order: products of tau with the relative bounds are neglected (they are below u tau).
    """
    e0 = UNDERFLOW_ABS[backend]
    with mp.workprec(200):
        if n == 1:
            return mpf(0)
        if is_pow2(n):
            return 2 * (n.bit_length() - 1) * n * e0
        m = conv_len(n)
        gg = g_n_upper(n) if g is None else g
        t2 = 2 * (m.bit_length() - 1) * m * e0
        r2 = mpmath.sqrt(2)
        return (
            2 * r2 * gg * n * e0
            + t2 * gg * mpmath.sqrt(mpf(n) / m)
            + 2 * r2 * e0
            + t2 / m
            + mpmath.sqrt(2 * n) * e0
            + 2 * r2 * e0 * mpmath.sqrt(n)
        )


def component_ulps_f64(v: BF, exact: BF) -> mpf:
    """|v - exact| in ulps of the exact value's binade (binary64); 0 for exact 0 if v is 0."""
    if exact[0] == 0:
        return mpf(0) if v[0] == 0 else mpf("inf")
    with mp.workprec(TRIG_BITS):
        x = to_mpf(exact)
        e = int(mpmath.floor(mpmath.log(abs(x), 2)))
        return abs(to_mpf(exact_add(v, neg(exact)))) / mpmath.ldexp(1, e - 52)


def plan_errors(n: int, backend: str) -> tuple[mpf, mpf]:
    """Largest twiddle and chirp error of the backend's plan (correctly rounded sin_cos model).

    f64: the largest componentwise error in ulps against the correctly rounded value's exact value;
    double-double: the largest complex relative error in u^2 (|w| = 1).
    """
    plan = make_plan(n, backend)
    length = plan.m
    pairs = [(plan.tw[k], unit_exact(*twiddle_s(k, length), REF_BITS)) for k in range(length // 2)]
    cps = [(plan.chirp[j], unit_exact(*chirp_s(j, n), REF_BITS)) for j in range(len(plan.chirp))]
    with mp.workprec(TRIG_BITS):
        if backend == "F64":

            def worst(ps: list[tuple[tuple[BF, BF], tuple[BF, BF]]]) -> mpf:
                return max(
                    (max(component_ulps_f64(a[0], b[0]), component_ulps_f64(a[1], b[1]))
                     for a, b in ps),
                    default=mpf(0),
                )  # fmt: skip

            return worst(pairs), worst(cps)
        u2 = UNIT["DD"]
        return (
            max((_cerr(a, b) for a, b in pairs), default=mpf(0)) / u2,
            max((_cerr(a, b) for a, b in cps), default=mpf(0)) / u2,
        )


def theta_dd(s: int, den: int) -> BF | None:
    """Return theta = pi_DD x (p'/(4 den)), correctly rounded double-double (None if exact)."""
    _q, pp = octant(s, den)
    if pp in (0, den):
        return None
    A = BinArith(DD_BITS)
    return A.mul(_pi_dd(), A.div_int(pp, 4 * den))


def reduction_indices(backend: str) -> tuple[int, float]:
    """Count the plan points of every registered length whose sin_cos reduces with k != 0.

    k = round(theta.hi / FRAC_PI_2_HI) as the crate's ``sin_cos`` computes it, theta.hi the
    leading binary64 word of the double-double theta. Returns (count of k != 0, the largest
    theta.hi / FRAC_PI_2_HI seen); every point with p' in (0, den) must give k = 0, so that
    REAL-DD-SIN-SMALL-REL-ERR's domain (no quadrant reduction) applies.
    """
    bad = 0
    worst = 0.0
    seen: set[tuple[int, int]] = set()
    for n in lengths(backend):
        length = n if is_pow2(n) else conv_len(n)
        pts = [twiddle_s(k, length) for k in range(length // 2)]
        if not is_pow2(n):
            pts += [chirp_s(j, n) for j in range(n)]
        for s, den in pts:
            q, pp = octant(s, den)
            del q
            key = (pp * (1 << 40) // den, den)
            if key in seen:
                continue
            seen.add(key)
            th = theta_dd(s, den)
            if th is None:
                continue
            ratio = to_float(th) / FRAC_PI_2_HI
            worst = max(worst, ratio)
            if round_half_away(ratio) != 0:
                bad += 1
    return bad, worst
