# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The vector harness's model: exact parsers, digest primitives and recipes (ROADMAP 3.1a).

ADR-0018 designs the shared test-support crate ``ferro-fidelity-vectors`` (API-012, TST-007,
DEP-018). This module is the Python model that ROADMAP 3.1b registers its rows from
(``tests/vectors/vectors-harness.toml``, TST-002, TST-006: the generator lands first):

* **Parsers.** :func:`parse_hex_f64` (the ``float.hex()`` form, exact, finite only),
  :func:`parse_raw_f64` (``f64:<16 hex>``, every bit pattern), :func:`parse_hex_u64` and
  :func:`parse_hex_u128` (1 to 16 or 32 lowercase hex digits), :func:`parse_decimal_int` and
  :func:`check_decimal_real`, and the two cell lists (:func:`parse_value_list`,
  :func:`parse_hex_words`). Each returns integers (bit patterns) or raises :class:`RejectedError`;
  a spelling the ADR does not list is rejected, never rounded.
* **Edge cases.** :data:`PARSER_CASES`, the inputs ADR-0018's pre-registration lists, with the
  outcome each parser gives (bits, or ``reject``).
* **Digest primitives.** :class:`Frame`: SHA-256 over little-endian bytes, a NaN binary64
  canonicalised to Rust's ``f64::NAN.to_bits()``, the sign of zero kept, the digest read as a
  big-endian decimal (:func:`decimal`).
* **Recipes.** :data:`RECIPES`, one per crate (``Recipe::FIXED`` ... ``::RNG``, the "named legacy
  modes" of founder decision V2), from each crate's ``tests/reproducibility_digest.rs``
  (ADR-0018's survey at 822b7a7, rechecked at 034397c). A choice a crate never makes is
  ``None``, and a frame refuses it, so a recipe cannot hash an item its crate does not.
  Recipes whose choices coincide (fixed and oracle; lsq and dual; fft and rng) hash the same
  bytes; they stay separate names because each crate's composite items differ.
* **Samples.** :func:`primitive_samples` and :func:`recipe_samples`: fixed call scripts, one per
  primitive and per recipe, with their digests and run counts.
* **Test inputs.** :class:`SplitMix64` (Steele, Lea and Flood 2014) and :func:`sha256_words`.

Only Python's ``struct``, ``hashlib`` and ``float.fromhex`` are used; no Rust source is read
except the digest tests of this repository, by the checks in ``tools/tests``.
"""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1
#: Rust's ``f64::NAN.to_bits()``, the canonical NaN of every digest framing.
CANONICAL_NAN = 0x7FF8_0000_0000_0000
#: Exponent bias and field widths of binary64.
EXP_BIAS = 1023
MANT_BITS = 52
MANT_DIGITS = 13
EXP_MAX_FIELD = 0x7FF


class RejectedError(ValueError):
    """A spelling outside the parser's grammar, or a value outside its type."""


_HEX_NORMAL = re.compile(r"(-?)0x1\.([0-9a-f]{1,13})p([+-])(0|[1-9][0-9]*)")
_HEX_ZERO = re.compile(r"(-?)0x0\.0p\+0")
_HEX_SUBNORMAL = re.compile(r"(-?)0x0\.([0-9a-f]{1,13})p-1022")
_RAW = re.compile(r"f64:([0-9a-f]{16})")
_HEX_INT = re.compile(r"[0-9a-f]+")
_DEC_INT = re.compile(r"-?(0|[1-9][0-9]*)")
_DEC_REAL = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-][0-9]+)?")


def _mantissa(digits: str) -> int:
    """Return the 52-bit fraction field of 1 to 13 hex digits, padded on the right."""
    return int(digits.ljust(MANT_DIGITS, "0"), 16)


def parse_hex_f64(s: str) -> int:
    """Return the binary64 bit pattern of a ``float.hex()`` spelling, exactly.

    Accepted: ``[-]0x1.<1..13 hex>p<sign><exponent>`` with the exponent in [-1022, 1023] and no
    leading zeros; ``[-]0x0.0p+0``; the subnormal form ``[-]0x0.<1..13 hex>p-1022`` with a
    non-zero fraction. Anything else raises :class:`RejectedError`, among them infinities, NaNs,
    uppercase digits, a fraction wider than 52 bits and an exponent outside binary64.
    """
    sign = 0
    m = _HEX_NORMAL.fullmatch(s)
    if m and m[3] + m[4] == "-0":
        raise RejectedError(f"a zero exponent is spelled p+0: {s!r}")
    if m:
        sign = 1 if m[1] else 0
        exp = int(m[4]) * (-1 if m[3] == "-" else 1)
        if not -(EXP_BIAS - 1) <= exp <= EXP_BIAS:
            raise RejectedError(f"exponent {exp} outside binary64: {s!r}")
        return sign << 63 | (exp + EXP_BIAS) << MANT_BITS | _mantissa(m[2])
    m = _HEX_ZERO.fullmatch(s)
    if m:
        return (1 if m[1] else 0) << 63
    m = _HEX_SUBNORMAL.fullmatch(s)
    if m:
        frac = _mantissa(m[2])
        if frac == 0:
            raise RejectedError(f"zero is spelled 0x0.0p+0, not {s!r}")
        return (1 if m[1] else 0) << 63 | frac
    raise RejectedError(f"not a float.hex() binary64: {s!r}")


def parse_raw_f64(s: str) -> int:
    """Return the bits of ``f64:<exactly 16 lowercase hex digits>``; every pattern is kept."""
    m = _RAW.fullmatch(s)
    if not m:
        raise RejectedError(f"not a raw-bit binary64: {s!r}")
    return int(m[1], 16)


def _parse_hex_int(s: str, max_digits: int) -> int:
    if not _HEX_INT.fullmatch(s) or len(s) > max_digits:
        raise RejectedError(f"not a hex integer of 1 to {max_digits} digits: {s!r}")
    return int(s, 16)


def parse_hex_u64(s: str) -> int:
    """Return a ``u64`` from 1 to 16 lowercase hex digits (no prefix, no sign)."""
    return _parse_hex_int(s, 16)


def parse_hex_u128(s: str) -> int:
    """Return a ``u128`` from 1 to 32 lowercase hex digits (no prefix, no sign)."""
    return _parse_hex_int(s, 32)


#: Ranges of the decimal-integer getters (``cell_u64``, ``cell_i64``, ``cell_i128``).
INT_RANGES = {
    "u64": (0, MASK64),
    "i64": (-(1 << 63), (1 << 63) - 1),
    "i128": (-(1 << 127), (1 << 127) - 1),
}


def parse_decimal_int(s: str, kind: str) -> int:
    """Return a decimal integer of type ``kind`` (``u64``, ``i64`` or ``i128``).

    The spelling is ``-?(0|[1-9][0-9]*)`` without ``-0``; the type's range bounds the length.
    """
    lo, hi = INT_RANGES[kind]
    if not _DEC_INT.fullmatch(s) or s == "-0":
        raise RejectedError(f"not a decimal integer: {s!r}")
    v = int(s)
    if not lo <= v <= hi:
        raise RejectedError(f"{s} outside {kind}")
    return v


def check_decimal_real(s: str) -> str:
    """Return a decimal real spelling unchanged if it is ``-?(0|[1-9]d*)[.d+][(e|E)(+|-)d+]``.

    The exponent carries its sign and may have leading zeros (lsq_nist writes ``E-03``); the
    integer part has none; a spelling whose digits are all zero has no minus sign. Every committed
    decimal-real cell matches.
    """
    mantissa = re.split("[eE]", s)[0]
    if not _DEC_REAL.fullmatch(s) or (s.startswith("-") and set(mantissa[1:]) <= {"0", "."}):
        raise RejectedError(f"not a decimal real: {s!r}")
    return s


def parse_value_list(s: str) -> list[tuple[int, int]]:
    """Return the ``(hi, lo)`` bit patterns of a ``;`` list; a single value has ``lo = +0.0``."""
    out = []
    for item in s.split(";"):
        parts = item.split(":")
        if len(parts) == 1:
            out.append((parse_hex_f64(parts[0]), 0))
        elif len(parts) == 2:
            out.append((parse_hex_f64(parts[0]), parse_hex_f64(parts[1])))
        else:
            raise RejectedError(f"not a value or hi:lo pair: {item!r}")
    return out


def parse_hex_words(s: str) -> list[int]:
    """Return the words of a single-space-separated list of 16-digit hex ``u64`` words."""
    words = s.split(" ")
    if any(len(w) != 16 for w in words):
        raise RejectedError(f"not a list of 16-digit hex words: {s!r}")
    return [parse_hex_u64(w) for w in words]


def f64_bits(x: float) -> int:
    """Return the bit pattern of a Python float."""
    return int(struct.unpack("<Q", struct.pack("<d", x))[0])


# --- edge cases --------------------------------------------------------------------------------

#: The parsers by the name the rows use.
PARSERS: dict[str, Callable[[str], object]] = {
    "hex_f64": parse_hex_f64,
    "raw_f64": parse_raw_f64,
    "hex_u64": parse_hex_u64,
    "hex_u128": parse_hex_u128,
    "dec_u64": lambda s: parse_decimal_int(s, "u64"),
    "dec_i64": lambda s: parse_decimal_int(s, "i64"),
    "dec_i128": lambda s: parse_decimal_int(s, "i128"),
    "dec_real": check_decimal_real,
    "value_list": parse_value_list,
    "hex_words": parse_hex_words,
}


@dataclass(frozen=True)
class ParserCase:
    """One parser input, whether the parser accepts it, and why it is registered."""

    name: str
    parser: str
    text: str
    accept: bool
    why: str


def _ok(name: str, parser: str, text: str, why: str) -> ParserCase:
    return ParserCase(name, parser, text, True, why)


def _no(name: str, parser: str, text: str, why: str) -> ParserCase:
    return ParserCase(name, parser, text, False, why)


#: ADR-0018's pre-registered parser edge cases (3.1b registers one row per case).
PARSER_CASES: tuple[ParserCase, ...] = (
    # float.hex() binary64
    _ok("HEX-ONE", "hex_f64", "0x1.0000000000000p+0", "1.0 as float.hex() writes it"),
    _ok("HEX-SHORT", "hex_f64", "0x1.8p+1", "one digit, padded on the right (3.0)"),
    _ok("HEX-NEG", "hex_f64", "-0x1.8000000000000p+1", "a negative normal (-3)"),
    _ok("HEX-ZERO", "hex_f64", "0x0.0p+0", "+0"),
    _ok("HEX-NEG-ZERO", "hex_f64", "-0x0.0p+0", "-0, the dual.toml spelling"),
    _ok("HEX-MIN-SUB", "hex_f64", "0x0.0000000000001p-1022", "the smallest subnormal"),
    _ok("HEX-MAX-SUB", "hex_f64", "0x0.fffffffffffffp-1022", "the largest subnormal"),
    _ok("HEX-MIN-NORMAL", "hex_f64", "0x1.0000000000000p-1022", "the smallest normal"),
    _ok("HEX-MAX", "hex_f64", "0x1.fffffffffffffp+1023", "the largest finite"),
    _no("HEX-WIDE", "hex_f64", "0x1.00000000000000p+0", "14 digits: wider than 52 bits"),
    _no("HEX-EXP-HIGH", "hex_f64", "0x1.0p+1024", "exponent above binary64"),
    _no("HEX-EXP-LOW", "hex_f64", "0x1.0p-1023", "a normal below the normal range"),
    _no("HEX-SUB-ZERO", "hex_f64", "0x0.0p-1022", "zero in the subnormal form"),
    _no("HEX-INF", "hex_f64", "inf", "infinity is not a float.hex() table spelling"),
    _no("HEX-NAN", "hex_f64", "nan", "NaN is not a float.hex() table spelling"),
    _no("HEX-UPPER-P", "hex_f64", "0x1.8P+1", "uppercase P"),
    _no("HEX-UPPER-DIGIT", "hex_f64", "0x1.Ap+1", "an uppercase hex digit"),
    _no("HEX-EXP-LEADING-ZERO", "hex_f64", "0x1.0p+01", "exponent with a leading zero"),
    _no("HEX-NO-SIGN", "hex_f64", "0x1.0p0", "exponent without a sign"),
    _no("HEX-EXP-MINUS-ZERO", "hex_f64", "0x1.0p-0", "a zero exponent is p+0, never p-0"),
    # raw bits
    _ok("RAW-POS-INF", "raw_f64", "f64:7ff0000000000000", "+inf, kept"),
    _ok("RAW-NEG-INF", "raw_f64", "f64:fff0000000000000", "-inf, kept"),
    _ok("RAW-QNAN", "raw_f64", "f64:7ff8000000000000", "the quiet NaN, kept"),
    _ok("RAW-NAN-PAYLOAD", "raw_f64", "f64:7ff4000000000001", "a signalling NaN payload, kept"),
    _ok("RAW-NEG-ZERO", "raw_f64", "f64:8000000000000000", "-0, kept"),
    _no("RAW-SHORT", "raw_f64", "f64:7ff000000000000", "15 digits"),
    _no("RAW-UPPER", "raw_f64", "f64:7FF0000000000000", "uppercase"),
    _no("RAW-NO-TAG", "raw_f64", "7ff0000000000000", "without the f64: tag"),
    # hex integers
    _ok("U64-ONE-DIGIT", "hex_u64", "a", "one digit"),
    _ok("U64-SIXTEEN", "hex_u64", "0123456789abcdef", "16 digits with a leading zero"),
    _ok("U64-MAX", "hex_u64", "ffffffffffffffff", "u64::MAX"),
    _no("U64-SEVENTEEN", "hex_u64", "10000000000000000", "17 digits"),
    _no("U64-PREFIX", "hex_u64", "0x1", "a 0x prefix"),
    _no("U64-EMPTY", "hex_u64", "", "empty"),
    _no("U64-UPPER", "hex_u64", "A", "an uppercase hex digit"),
    _ok("U128-ONE-DIGIT", "hex_u128", "0", "one digit, zero"),
    _ok("U128-MAX", "hex_u128", "f" * 32, "u128::MAX"),
    _no("U128-THIRTY-THREE", "hex_u128", "1" + "0" * 32, "33 digits"),
    # decimal integers
    _ok("DEC-ZERO", "dec_u64", "0", "zero"),
    _ok("DEC-U64-MAX", "dec_u64", str(MASK64), "u64::MAX"),
    _no("DEC-U64-OVER", "dec_u64", str(MASK64 + 1), "u64::MAX + 1"),
    _no("DEC-U64-NEG", "dec_u64", "-1", "negative for u64"),
    _ok("DEC-I64-MIN", "dec_i64", str(-(1 << 63)), "i64::MIN, 20 characters"),
    _ok("DEC-I64-MAX", "dec_i64", str((1 << 63) - 1), "i64::MAX"),
    _no("DEC-LEADING-ZERO", "dec_i64", "007", "leading zeros"),
    _no("DEC-NEG-ZERO", "dec_i64", "-0", "-0 is not an integer spelling"),
    _no("DEC-PLUS", "dec_i64", "+1", "a plus sign"),
    _ok("DEC-I128-MIN", "dec_i128", str(-(1 << 127)), "i128::MIN"),
    _no("DEC-I128-OVER", "dec_i128", str(1 << 127), "i128::MAX + 1"),
    # decimal reals (checked text)
    _ok("REAL-PLAIN", "dec_real", "-1.25", "a plain decimal"),
    _ok("REAL-INT", "dec_real", "3", "an integer spelling"),
    _ok("REAL-EXP-LOWER", "dec_real", "1.5e-300", "lowercase exponent"),
    _ok(
        "REAL-EXP-UPPER", "dec_real", "0.429796848199937E-03", "uppercase E, exponent 03 (lsq_nist)"
    ),
    _no("REAL-EXP-UNSIGNED", "dec_real", "1e5", "an exponent without a sign"),
    _no("REAL-NEG-ZERO", "dec_real", "-0", "-0 is not a real spelling"),
    _no("REAL-INT-LEADING-ZERO", "dec_real", "007.5", "leading zeros before the point"),
    _no("REAL-NO-INT-PART", "dec_real", ".5", "no digit before the point"),
    _no("REAL-HEX", "dec_real", "0x1.0p+0", "a hex float is not a decimal real"),
    _no("REAL-INF", "dec_real", "inf", "infinity"),
    # cell lists
    _ok("LIST-SINGLE", "value_list", "0x1.0000000000000p+0", "one value, lo = +0"),
    _ok(
        "LIST-PAIRS", "value_list", "0x1.0p+0:-0x1.0p-54;-0x1.8p+1", "a hi:lo pair, then one value"
    ),
    _no("LIST-EMPTY", "value_list", "", "empty"),
    _no("LIST-TRIPLE", "value_list", "0x1.0p+0:0x0.0p+0:0x0.0p+0", "three parts"),
    _ok("WORDS-TWO", "hex_words", "0000000000000001 ffffffffffffffff", "two words"),
    _no("WORDS-SHORT", "hex_words", "1 ffffffffffffffff", "a word of fewer than 16 digits"),
    _no("WORDS-DOUBLE-SPACE", "hex_words", "0000000000000001  ffffffffffffffff", "two spaces"),
)


def run_case(case: ParserCase) -> object | None:
    """Return the parser's result for a case, or ``None`` if the parser rejects it."""
    try:
        return PARSERS[case.parser](case.text)
    except RejectedError:
        return None


def parser_case_failures() -> list[str]:
    """Independent checks of the parsers on their own edge cases.

    Every accepted ``float.hex()`` result must equal Python's ``float.fromhex`` read back exactly
    (``float.hex`` of the value round-trips), every accepted hex integer ``int(text, 16)``, and the
    case names unique.
    """
    out = []
    names = [c.name for c in PARSER_CASES]
    if len(set(names)) != len(names):
        out.append("duplicate parser case names")
    for c in PARSER_CASES:
        got = run_case(c)
        if c.parser == "hex_f64" and isinstance(got, int):
            want = f64_bits(float.fromhex(c.text))
            if got != want:
                out.append(f"{c.name}: bits {got:#018x}, float.fromhex gives {want:#018x}")
    return out


# --- digest primitives and recipes ----------------------------------------------------------------


@dataclass(frozen=True)
class Recipe:
    """The choices that differ between the crates' digest framings (ADR-0018, D2).

    ``None`` means the crate's digest never hashes that item; a :class:`Frame` refuses it.
    """

    name: str
    names_count_runs: bool
    size_bytes: int | None
    list_prefix: bool | None
    bool_bytes: int | None
    source: str


#: One recipe per crate, from each ``crates/<crate>/tests/reproducibility_digest.rs`` (034397c).
RECIPES: tuple[Recipe, ...] = (
    Recipe("FIXED", True, None, None, None, "Hasher::name counts; raw i128, opt, f64, product"),
    Recipe("ORACLE", True, None, None, None, "Hasher::name counts; f64, int i128, count u64"),
    Recipe("REAL", False, None, None, 1, "Hasher::section; word, real (hi, lo), flag one byte"),
    Recipe("SPECIAL", False, None, None, None, "Hasher::section; real (hi, lo)"),
    Recipe("ROOTS", False, None, None, None, "Hasher::section; real (hi, lo), count u32"),
    Recipe("QUAD", False, 4, None, None, "Hasher::section; real, count u32, size as u32"),
    Recipe("LSQ", True, 8, False, None, "Hasher::name counts; reals unprefixed, size u64"),
    Recipe("ODE", True, 8, False, 4, "Log buffer; reals unprefixed, size u64, flag as u32"),
    Recipe("DUAL", True, 8, False, None, "Hasher::name counts; dual unprefixed, size u64"),
    Recipe("FFT", True, 8, True, None, "Hasher::name counts; reals with a u64 length, text"),
    Recipe("RNG", True, 8, True, None, "Hasher::name counts; words with a u64 length, text"),
)
RECIPE_BY_NAME = {r.name: r for r in RECIPES}


class RecipeError(ValueError):
    """A frame asked to hash an item its recipe does not define."""


class FrameRangeError(ValueError):
    """A primitive given a value outside its type (Rust's type would not hold it)."""


def _in_range(v: int, lo: int, hi: int, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise FrameRangeError(f"{v!r} is not a {what}")
    return v


class Frame:
    """The shared digest primitives over one recipe, as ADR-0018's ``Frame``.

    The model writes every item straight into one byte stream. The ode crate does not: it writes
    each run's items into a ``Log`` byte buffer, interleaved with the observer's records, and
    flushes the buffer into the hash afterwards. The bytes hashed are the same, but the order of
    writes differs from the order of calls, so 3.1c needs either nested frames (a buffer frame
    appended to its parent) or a buffer the ode recipe flushes; this model does not cover that.
    """

    def __init__(self, recipe: Recipe | None = None) -> None:
        """Start an empty frame; without a recipe only the recipe-free primitives work."""
        self.recipe = recipe
        self.buf = bytearray()
        self.runs = 0

    def _recipe(self, item: str) -> Recipe:
        if self.recipe is None:
            raise RecipeError(f"no recipe: {item} need one")
        return self.recipe

    def bytes(self, b: bytes) -> None:
        """Write raw bytes, unframed."""
        self.buf += b

    def text(self, s: str) -> None:
        """Write UTF-8 text, unframed."""
        self.buf += s.encode("utf-8")

    def u8(self, v: int) -> None:
        """Write one byte."""
        self.buf += struct.pack("<B", _in_range(v, 0, 0xFF, "u8"))

    def u32(self, v: int) -> None:
        """Write a little-endian ``u32``."""
        self.buf += struct.pack("<I", _in_range(v, 0, 0xFFFF_FFFF, "u32"))

    def u64(self, v: int) -> None:
        """Write a little-endian ``u64``."""
        self.buf += struct.pack("<Q", _in_range(v, 0, MASK64, "u64"))

    def i128(self, v: int) -> None:
        """Write a little-endian two's-complement ``i128``."""
        v = _in_range(v, -(1 << 127), (1 << 127) - 1, "i128")
        self.buf += v.to_bytes(16, "little", signed=True)

    def u128(self, v: int) -> None:
        """Write a little-endian ``u128``."""
        self.buf += _in_range(v, 0, MASK128, "u128").to_bytes(16, "little")

    def tag(self, present: bool) -> None:
        """Write one byte, 0 or 1."""
        if not isinstance(present, bool):
            raise FrameRangeError(f"{present!r} is not a bool")
        self.u8(int(present))

    def f64(self, bits: int) -> None:
        """Write one binary64 word given by its bits; any NaN becomes the canonical NaN."""
        bits = _in_range(bits, 0, MASK64, "binary64 bit pattern")
        is_nan = (bits >> MANT_BITS) & EXP_MAX_FIELD == EXP_MAX_FIELD and bits & ((1 << 52) - 1)
        self.u64(CANONICAL_NAN if is_nan else bits)

    def dd(self, hi: int, lo: int) -> None:
        """Write a double word as two :meth:`f64` words."""
        self.f64(hi)
        self.f64(lo)

    def name(self, s: str) -> None:
        """Write a run or section name; it counts a run when the recipe says so."""
        recipe = self._recipe("names")
        self.text(s)
        if recipe.names_count_runs:
            self.runs += 1

    def size(self, n: int) -> None:
        """Write a size in the recipe's width."""
        width = self._recipe("sizes").size_bytes
        if width is None:
            raise RecipeError(f"{self._recipe('sizes').name} does not hash sizes")
        if width == 4:
            self.u32(n)
        else:
            self.u64(n)

    def flag(self, b: bool) -> None:
        """Write a boolean as one byte or a ``u32``, per the recipe."""
        width = self._recipe("booleans").bool_bytes
        if width is None:
            raise RecipeError(f"{self._recipe('booleans').name} does not hash booleans")
        if width == 1:
            self.u8(int(b))
        else:
            self.u32(int(b))

    def _prefix(self, n: int) -> None:
        prefix = self._recipe("lists").list_prefix
        if prefix is None:
            raise RecipeError(f"{self._recipe('lists').name} does not hash lists")
        if prefix:
            self.u64(n)

    def dd_list(self, xs: Sequence[tuple[int, int]]) -> None:
        """Write a list of double words with the recipe's prefix choice."""
        self._prefix(len(xs))
        for hi, lo in xs:
            self.dd(hi, lo)

    def u64_list(self, ws: Sequence[int]) -> None:
        """Write a list of ``u64`` words with the recipe's prefix choice."""
        self._prefix(len(ws))
        for w in ws:
            self.u64(w)

    def finish(self) -> tuple[str, str, int]:
        """Return the SHA-256 (hex), the decimal digest and the run count."""
        d = hashlib.sha256(bytes(self.buf)).digest()
        return d.hex(), decimal(d), self.runs


def decimal(b: bytes) -> str:
    """Return bytes read as a big-endian unsigned integer, in decimal."""
    return str(int.from_bytes(b, "big"))


#: The byte strings of the crates' ``digest_decimal_conversion`` tests (the u32 case is real's
#: only), plus a 32-byte digest.
DECIMAL_CASES: tuple[tuple[str, bytes], ...] = (
    ("ZERO", bytes(2)),
    ("ONE-SHIFTED", bytes([1, 0])),
    ("U32-MAX", bytes([0xFF] * 4)),
    ("U64-MAX", bytes([0xFF] * 8)),
    ("SHA256-EMPTY", hashlib.sha256(b"").digest()),
)

#: Bit patterns the samples use: +-0, +-inf, the canonical NaN, a NaN payload of each sign, 1.0.
SAMPLE_F64 = (
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x7FF0_0000_0000_0000,
    0xFFF0_0000_0000_0000,
    CANONICAL_NAN,
    0x7FF4_0000_0000_0001,
    0xFFF8_0000_0000_0001,
    0x3FF0_0000_0000_0000,
)
SAMPLE_INT = (0, 1, -1, -(1 << 127), (1 << 127) - 1)


def primitive_samples() -> dict[str, tuple[str, str, int]]:
    """Return one sample digest per recipe-free primitive (fixed call scripts)."""
    scripts: dict[str, tuple[str, tuple[object, ...]]] = {
        "BYTES": ("bytes", (b"", b"\x00", b"\xff\x01")),
        "TEXT": ("text", ("", "run", "\u00b5s \u2212 \u00e9")),
        "U8": ("u8", (0, 1, 0xFF)),
        "U32": ("u32", (0, 1, 0xFFFF_FFFF)),
        "U64": ("u64", (0, 1, MASK64)),
        "I128": ("i128", SAMPLE_INT),
        "U128": ("u128", (0, 1, MASK128)),
        "TAG": ("tag", (False, True)),
        "F64": ("f64", SAMPLE_F64),
    }
    out = {}
    for name, (method, values) in scripts.items():
        fr = Frame()
        call = getattr(fr, method)
        for v in values:
            call(v)
        out[name] = fr.finish()
    fr = Frame()
    for b in SAMPLE_F64:
        fr.dd(b, b ^ 1 << 63)
    out["DD"] = fr.finish()
    return out


def _recipe_script(f: Frame) -> None:
    """Run the one call script of every recipe; items the recipe lacks are skipped."""
    r = f._recipe("the recipe script")
    f.name("first")
    f.f64(SAMPLE_F64[7])
    f.dd(SAMPLE_F64[6], SAMPLE_F64[1])
    f.u32(7)
    f.u64(MASK64)
    f.i128(-1)
    f.tag(True)
    if r.size_bytes is not None:
        f.size(3)
    if r.bool_bytes is not None:
        f.flag(True)
        f.flag(False)
    if r.list_prefix is not None:
        f.dd_list([(SAMPLE_F64[7], SAMPLE_F64[0]), (SAMPLE_F64[5], SAMPLE_F64[1])])
        f.u64_list([1, MASK64])
        f.dd_list([])
    f.name("second")
    f.text("Err(EmptyRange)")


def recipe_samples() -> dict[str, tuple[str, str, int]]:
    """Return each recipe's digest and run count over :func:`_recipe_script`."""
    out = {}
    for r in RECIPES:
        fr = Frame(r)
        _recipe_script(fr)
        out[r.name] = fr.finish()
    return out


# --- test inputs --------------------------------------------------------------------------------

SPLITMIX_GAMMA = 0x9E37_79B9_7F4A_7C15
SPLITMIX_M1 = 0xBF58_476D_1CE4_E5B9
SPLITMIX_M2 = 0x94D0_49BB_1331_11EB


class SplitMix64:
    """SplitMix64 (Steele, Lea and Flood 2014), the core the five test copies share."""

    def __init__(self, seed: int) -> None:
        """Start at ``seed``."""
        self.state = seed & MASK64

    def next_u64(self) -> int:
        """Return the next output."""
        self.state = (self.state + SPLITMIX_GAMMA) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * SPLITMIX_M1) & MASK64
        z = ((z ^ (z >> 27)) * SPLITMIX_M2) & MASK64
        return z ^ (z >> 31)


def sha256_words(label: str, n: int) -> list[int]:
    """Return ``n`` words of SHA-256 counter mode: ``sha256(label || i as u64 LE)``, 4 LE words."""
    out: list[int] = []

    def blocks() -> Iterator[bytes]:
        i = 0
        while True:
            yield hashlib.sha256(label.encode("utf-8") + i.to_bytes(8, "little")).digest()
            i += 1

    for d in blocks():
        out += [int.from_bytes(d[j : j + 8], "little") for j in range(0, 32, 8)]
        if len(out) >= n:
            return out[:n]
    raise AssertionError("unreachable")  # pragma: no cover


#: Seeds and labels of the test-input samples.
SPLITMIX_SEEDS = (0, 1, MASK64)
SPLITMIX_SAMPLE_LEN = 4
SHA256_WORDS_SAMPLES = (("vectors-harness", 6), ("", 1))
