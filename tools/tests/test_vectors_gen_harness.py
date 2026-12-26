# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the vector-harness part of ``vectors_gen`` (ROADMAP 3.1a; TST-006, API-012, ADR-0018).

Independent checks of the model that 3.1b registers ``tests/vectors/vectors-harness.toml`` from:

* the ``float.hex()`` parser exact against Python's ``float.fromhex`` on its edge cases and on
  seeded normal and subnormal bit patterns; a fraction one digit wider, an exponent one step
  outside binary64 and the other ADR-listed spellings rejected;
* the raw-bit, hex-integer, decimal and list parsers against ``int(text, base)`` and the type
  ranges, and every cell of the committed tables in the columns they parse (fixed_point raw bits,
  rng hex integers and words, lsq_nist decimal reals with an uppercase ``E``, dual lists) accepted;
* the digest primitives against byte strings built here with ``struct``; NaN payloads
  canonicalised, the sign of zero kept; a recipe refusing an item its crate never hashes;
* every recipe against the hasher in its crate's ``tests/reproducibility_digest.rs`` (a planted
  wrong width caught), the decimal conversion against each crate's ``digest_decimal_conversion``
  cases, SplitMix64 against the public-domain reference and the counter-mode words against the 9.1
  model.

No numeric literal is an expected value (TST-001): expected values come from Python's own
conversions, the type ranges or the cited references.
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
import struct
from collections.abc import Iterator
from pathlib import Path

import pytest

from vectors_gen import golden, harness_cli
from vectors_gen import harness_model as hm

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "vectors" / "golden"


def _cells(table: str, column: str) -> Iterator[str]:
    lines = (GOLDEN / f"{table}.csv").read_text(encoding="utf-8").splitlines()
    rows = csv.DictReader(line for line in lines if not line.startswith("#"))
    for row in rows:
        yield row[column]


#: The decimal-real columns of the committed tables (ADR-0018's survey).
REAL_COLUMNS = (
    ("aps_roots", "root"),
    ("aps_roots", "bracket_lo"),
    ("carlson_rd", "rd"),
    ("dual_compositions", "exact_jacobian"),
    ("dual_derivatives", "exact_derivative"),
    ("dual_derivatives", "weight"),
    ("erf", "erf"),
    ("fft_transforms", "X_re"),
    ("gauss_kronrod", "node"),
    ("gauss_legendre", "weight"),
    ("lsq_nist", "reference"),
    ("lsq_well", "reference"),
    ("rng_normals", "z1"),
)


def _bits(x: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", x))[0])


_LOWER_HEX = set("0123456789abcdef")


def _hex_digits(s: str, lo: int, hi: int) -> bool:
    return lo <= len(s) <= hi and set(s) <= _LOWER_HEX


def _unsigned_no_lz(s: str) -> bool:
    return s.isascii() and s.isdigit() and (s == "0" or s[0] != "0")


def _ref_hex_f64(s: str) -> bool:
    """Accept per the ADR-0018 amendment of 2026-12-24, written without the model's regexes."""
    body = s.removeprefix("-")
    if body == "0x0.0p+0":
        return True
    if not body.startswith(("0x1.", "0x0.")) or "p" not in body:
        return False
    frac, _, exp = body[4:].partition("p")
    if not _hex_digits(frac, 1, 13) or exp[:1] not in ("+", "-"):
        return False
    if body.startswith("0x0."):
        return exp == "-1022" and int(frac, 16) != 0
    if not _unsigned_no_lz(exp[1:]) or exp == "-0":
        return False
    e = int(exp)
    return -1022 <= e <= 1023  # lint: allow-literal(binary64 exponent range, IEEE 754)


def _ref_raw_f64(s: str) -> bool:
    return s.startswith("f64:") and _hex_digits(s[4:], 16, 16)


def _ref_dec_int(s: str, kind: str) -> bool:
    lo, hi = hm.INT_RANGES[kind]
    body = s.removeprefix("-")
    if not _unsigned_no_lz(body) or s == "-0":
        return False
    return lo <= int(s) <= hi


def _ref_dec_real(s: str) -> bool:
    body = s.removeprefix("-")
    mant, sep, exp = body.replace("E", "e").partition("e")
    if sep and (exp[:1] not in ("+", "-") or not (exp[1:].isascii() and exp[1:].isdigit())):
        return False
    whole, dot, frac = mant.partition(".")
    if not _unsigned_no_lz(whole) or (dot and not (frac.isascii() and frac.isdigit())):
        return False
    return not (s.startswith("-") and set(mant) <= {"0", "."})


def _ref_value_list(s: str) -> bool:
    items = s.split(";")
    return all(
        1 <= len(i.split(":")) <= 2 and all(_ref_hex_f64(p) for p in i.split(":")) for i in items
    )


def _ref_words(s: str) -> bool:
    return all(_hex_digits(w, 16, 16) for w in s.split(" "))


REFERENCE = {
    "hex_f64": _ref_hex_f64,
    "raw_f64": _ref_raw_f64,
    "hex_u64": lambda s: _hex_digits(s, 1, 16),
    "hex_u128": lambda s: _hex_digits(s, 1, 32),
    "dec_u64": lambda s: _ref_dec_int(s, "u64"),
    "dec_i64": lambda s: _ref_dec_int(s, "i64"),
    "dec_i128": lambda s: _ref_dec_int(s, "i128"),
    "dec_real": _ref_dec_real,
    "value_list": _ref_value_list,
    "hex_words": _ref_words,
}

#: The spellings the ADR-0018 amendment of 2026-12-24 names as rejected, by parser.
AMENDMENT_REJECTS = (
    ("hex_f64", "0x1.Ap+1"),
    ("hex_f64", "0x1.8P+1"),
    ("hex_f64", "0x1.0p0"),
    ("hex_f64", "0x1.0p+01"),
    ("hex_f64", "0x1.0p-0"),
    ("hex_f64", "0x0.0p-1022"),
    ("raw_f64", "f64:7FF0000000000000"),
    ("hex_u64", "A"),
    ("dec_i64", "-0"),
    ("dec_i64", "+1"),
    ("dec_i64", "007"),
    ("dec_real", ".5"),
    ("dec_real", "0x1.0p+0"),
    ("dec_real", "inf"),
    ("value_list", "0x1.0p+0:0x0.0p+0:0x0.0p+0"),
    ("hex_words", "0000000000000001  ffffffffffffffff"),
)


# Verifies: TST-006, API-012
def test_every_case_has_its_registered_outcome_under_an_independent_grammar() -> None:
    for c in hm.PARSER_CASES:
        assert REFERENCE[c.parser](c.text) == c.accept, c.name
        assert (hm.run_case(c) is not None) == c.accept, c.name
    assert any(not c.accept for c in hm.PARSER_CASES)


# Verifies: TST-006, API-012
def test_every_spelling_the_amendment_rejects_is_a_registered_rejected_case() -> None:
    registered = {(c.parser, c.text) for c in hm.PARSER_CASES if not c.accept}
    for parser, text in AMENDMENT_REJECTS:
        assert (parser, text) in registered, text
        with pytest.raises(hm.RejectedError):
            hm.PARSERS[parser](text)


# Verifies: TST-006, API-012
def test_reference_grammar_agrees_with_the_model_on_seeded_mutated_spellings() -> None:
    rnd = random.Random(harness_cli.SWEEP_SEED + 4)  # noqa: S311 - reproducible test inputs
    alphabet = "0123456789abcdefABCDEFxpP+-.:; eEf64"
    seeds = [c.text for c in hm.PARSER_CASES if c.accept and c.text]
    for _ in range(4000):  # lint: allow-literal(sample count)
        c = rnd.choice([c for c in hm.PARSER_CASES if c.accept and c.text])
        mix = 0.2  # lint: allow-literal(share of mutations started from another case)
        t = list(rnd.choice(seeds) if rnd.random() < mix else c.text)
        i = rnd.randrange(len(t))
        op = rnd.randrange(3)
        if op == 0:
            t[i] = rnd.choice(alphabet)
        elif op == 1:
            t.insert(i, rnd.choice(alphabet))
        elif len(t) > 1:
            del t[i]
        text = "".join(t)
        try:
            hm.PARSERS[c.parser](text)
            got = True
        except hm.RejectedError:
            got = False
        assert got == REFERENCE[c.parser](text), (c.parser, text)


# Verifies: TST-006, API-012
def test_parser_cases_have_no_finding_and_unique_names() -> None:
    assert hm.parser_case_failures() == []
    names = [c.name for c in hm.PARSER_CASES]
    assert len(names) == len(set(names))
    assert {c.parser for c in hm.PARSER_CASES} == set(hm.PARSERS)


# Verifies: TST-006, API-012
def test_every_accepted_hex_case_equals_float_fromhex() -> None:
    accepted = 0
    for c in hm.PARSER_CASES:
        if c.parser != "hex_f64":
            continue
        got = hm.run_case(c)
        if got is not None:
            accepted += 1
            assert got == _bits(float.fromhex(c.text)), c.name
    assert accepted > 0


# Verifies: TST-006, API-012
def test_float_hex_round_trips_on_seeded_normals_and_subnormals() -> None:
    assert harness_cli.sweep_failures() == []
    rnd = random.Random(harness_cli.SWEEP_SEED + 1)  # noqa: S311 - reproducible test inputs
    for _ in range(2000):  # lint: allow-literal(sample count)
        bits = rnd.getrandbits(hm.MANT_BITS) | rnd.getrandbits(1) << 63  # subnormal or zero
        x = struct.unpack("<d", struct.pack("<Q", bits))[0]
        assert hm.parse_hex_f64(x.hex()) == bits
    for _ in range(2000):  # lint: allow-literal(sample count)
        digits = rnd.randint(1, hm.MANT_DIGITS)
        frac = rnd.getrandbits(4 * digits) | 1  # the last digit non-zero: a true short spelling
        e = rnd.randint(1 - hm.EXP_BIAS, hm.EXP_BIAS)
        text = f"0x1.{frac:0{digits}x}p{e:+d}"
        assert hm.parse_hex_f64(text) == _bits(float.fromhex(text)), text


# Verifies: TST-006, API-012
def test_one_more_digit_or_one_more_exponent_step_is_rejected() -> None:
    rnd = random.Random(harness_cli.SWEEP_SEED + 2)  # noqa: S311 - reproducible test inputs
    for _ in range(500):
        x = rnd.uniform(-1.0, 1.0) * 2.0 ** rnd.randint(-1000, 1000)
        mant, exp = x.hex().split("p")
        with pytest.raises(hm.RejectedError):
            hm.parse_hex_f64(f"{mant}0p{exp}")
    top = hm.EXP_BIAS
    assert hm.parse_hex_f64(f"0x1.0p+{top}") == _bits(2.0**top)
    for bad in (f"0x1.0p+{top + 1}", f"0x1.0p-{top}"):
        with pytest.raises(hm.RejectedError):
            hm.parse_hex_f64(bad)
    for special in (math.inf, -math.inf, math.nan):
        with pytest.raises(hm.RejectedError):
            hm.parse_hex_f64(special.hex())


# Verifies: TST-006, API-012
def test_raw_bits_keep_every_pattern() -> None:
    rnd = random.Random(harness_cli.SWEEP_SEED + 3)  # noqa: S311 - reproducible test inputs
    patterns = [rnd.getrandbits(64) for _ in range(2000)]  # lint: allow-literal(sample count)
    patterns += [_bits(math.inf), _bits(-math.inf), hm.CANONICAL_NAN, hm.CANONICAL_NAN | 1]
    for bits in patterns:
        assert hm.parse_raw_f64(f"f64:{bits:016x}") == bits
    for c in hm.PARSER_CASES:
        if c.parser == "raw_f64" and hm.run_case(c) is not None:
            assert hm.run_case(c) == int(c.text.removeprefix("f64:"), 16)


# Verifies: TST-006, API-012
@pytest.mark.parametrize(("parser", "digits"), [(hm.parse_hex_u64, 16), (hm.parse_hex_u128, 32)])
def test_hex_integers_by_width(parser: object, digits: int) -> None:
    assert callable(parser)
    for n in range(1, digits + 1):
        s = "f" * n
        assert parser(s) == int(s, 16)
    with pytest.raises(hm.RejectedError):
        parser("1" + "0" * digits)


# Verifies: TST-006, API-012
@pytest.mark.parametrize("kind", sorted(hm.INT_RANGES))
def test_decimal_integers_at_their_range_edges(kind: str) -> None:
    lo, hi = hm.INT_RANGES[kind]
    assert hm.parse_decimal_int(str(lo), kind) == lo
    assert hm.parse_decimal_int(str(hi), kind) == hi
    for bad in (str(lo - 1), str(hi + 1)):
        with pytest.raises(hm.RejectedError):
            hm.parse_decimal_int(bad, kind)


# Verifies: TST-006, API-012
def test_every_committed_cell_of_the_parsed_columns_is_accepted() -> None:
    raw = [
        c for col in ("a", "checked") for c in _cells("fixed_point", col) if c.startswith("f64:")
    ]
    assert raw
    assert all(hm.parse_raw_f64(c) >= 0 for c in raw)
    assert any(hm.parse_raw_f64(c) == _bits(math.inf) for c in raw)
    for table, column, parser in (
        ("rng_normals", "k1", hm.parse_hex_u128),
        ("rng_normals", "j2", hm.parse_hex_u128),
        ("rng_integers", "s", hm.parse_hex_u64),
        ("rng_uniforms", "numerator", hm.parse_hex_u128),
    ):
        cells = list(_cells(table, column))
        assert cells
        for c in cells:
            assert parser(c) == int(c, 16), (table, column, c)
    for c in _cells("rng_normals", "words"):
        assert hm.parse_hex_words(c) == [int(w, 16) for w in c.split(" ")]
    upper = [c for c in _cells("lsq_nist", "reference") if c]
    assert any("E" in c for c in upper)
    for table, column in REAL_COLUMNS:
        cells = [c for c in _cells(table, column) if c]
        assert cells, (table, column)
        for c in cells:
            assert hm.check_decimal_real(c) == c, (table, column, c)
            assert _ref_dec_real(c), (table, column, c)
    for c in _cells("dual_derivatives", "args"):
        values = hm.parse_value_list(c)
        for item, (hi, lo) in zip(c.split(";"), values, strict=True):
            parts = item.split(":")
            assert hi == _bits(float.fromhex(parts[0]))
            assert lo == (_bits(float.fromhex(parts[1])) if len(parts) == 2 else 0)


# Verifies: TST-006, API-012
def test_primitives_against_struct() -> None:
    def frame(method: str, values: tuple[object, ...]) -> str:
        f = hm.Frame()
        for v in values:
            getattr(f, method)(v)
        return f.finish()[0]

    def sha(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()

    ints = (0, 1, -1)
    assert frame("u32", (0, 1)) == sha(struct.pack("<II", 0, 1))
    assert frame("u64", (0, hm.MASK64)) == sha(struct.pack("<QQ", 0, hm.MASK64))
    assert frame("i128", ints) == sha(b"".join(v.to_bytes(16, "little", signed=True) for v in ints))
    assert frame("tag", (False, True)) == sha(struct.pack("<BB", 0, 1))
    assert frame("text", ("é",)) == sha("é".encode())
    assert frame("u8", (0, 0xFF)) == sha(struct.pack("<BB", 0, 0xFF))
    assert frame("bytes", (b"\x00\xff", b"")) == sha(b"\x00\xff")
    big = (1 << 64) | 2
    assert frame("u128", (big,)) == sha(struct.pack("<QQ", 2, 1))
    payload = hm.CANONICAL_NAN | 1
    assert frame("f64", (payload,)) == sha(struct.pack("<d", math.nan))
    negative_nan = hm.CANONICAL_NAN | 1 << 63 | 1
    assert frame("f64", (negative_nan,)) == sha(struct.pack("<Q", hm.CANONICAL_NAN))
    for inf in (math.inf, -math.inf):
        assert frame("f64", (_bits(inf),)) == sha(struct.pack("<d", inf))
    pair = hm.Frame()
    pair.dd(_bits(1.0), _bits(-(2.0**-54)))
    assert pair.finish()[0] == sha(struct.pack("<dd", 1.0, -(2.0**-54)))
    assert frame("f64", (_bits(-0.0),)) == sha(struct.pack("<d", -0.0))
    assert frame("f64", (_bits(-0.0),)) != frame("f64", (_bits(0.0),))


# Verifies: TST-006, API-012
def test_recipe_bytes_and_refusals() -> None:
    rng = hm.Frame(hm.RECIPE_BY_NAME["RNG"])
    rng.name("r")
    rng.size(2)
    rng.u64_list([1, 2])
    want = b"r" + struct.pack("<QQQQ", 2, 2, 1, 2)
    assert rng.finish()[0] == hashlib.sha256(want).hexdigest()
    assert rng.runs == 1
    quad = hm.Frame(hm.RECIPE_BY_NAME["QUAD"])
    quad.name("q")
    quad.size(2)
    assert quad.finish()[0] == hashlib.sha256(b"q" + struct.pack("<I", 2)).hexdigest()
    assert quad.runs == 0
    ode = hm.Frame(hm.RECIPE_BY_NAME["ODE"])
    ode.flag(True)
    real = hm.Frame(hm.RECIPE_BY_NAME["REAL"])
    real.flag(True)
    assert ode.finish()[0] == hashlib.sha256(struct.pack("<I", 1)).hexdigest()
    assert real.finish()[0] == hashlib.sha256(struct.pack("<B", 1)).hexdigest()
    fixed = hm.Frame(hm.RECIPE_BY_NAME["FIXED"])
    with pytest.raises(hm.RecipeError):
        fixed.size(1)
    with pytest.raises(hm.RecipeError):
        fixed.flag(True)
    with pytest.raises(hm.RecipeError):
        fixed.u64_list([])
    with pytest.raises(hm.RecipeError):
        hm.Frame().name("no recipe")
    xs = [(_bits(1.0), _bits(2.0**-60)), (_bits(-3.0), _bits(0.0))]
    body = struct.pack("<dddd", 1.0, 2.0**-60, -3.0, 0.0)
    for name, prefix in (("FFT", struct.pack("<Q", len(xs))), ("LSQ", b"")):
        lst = hm.Frame(hm.RECIPE_BY_NAME[name])
        lst.dd_list(xs)
        assert lst.finish()[0] == hashlib.sha256(prefix + body).hexdigest(), name
    named = hm.Frame(hm.RECIPE_BY_NAME["FFT"])
    named.name("\u00b5-run \u2212 \u00e9")
    assert named.finish()[0] == hashlib.sha256("\u00b5-run \u2212 \u00e9".encode()).hexdigest()


# Verifies: TST-006, API-012
@pytest.mark.parametrize(
    ("method", "value"),
    [
        ("u8", 1 << 8),
        ("u8", -1),
        ("u32", 1 << 32),
        ("u64", 1 << 64),
        ("u64", -1),
        ("i128", 1 << 127),
        ("i128", -(1 << 127) - 1),
        ("u128", 1 << 128),
        ("f64", 1 << 64),
        ("f64", -1),
        ("tag", 1),
    ],
)
def test_primitives_refuse_values_outside_their_type(method: str, value: int) -> None:
    with pytest.raises(hm.FrameRangeError):
        getattr(hm.Frame(), method)(value)


# Verifies: TST-006, API-012
def test_recipes_match_each_crates_digest_hasher(monkeypatch: pytest.MonkeyPatch) -> None:
    assert harness_cli.recipe_source_failures() == []
    assert {r.name for r in hm.RECIPES} == set(harness_cli.RECIPE_CRATES)
    wrong = tuple(
        hm.Recipe(r.name, r.names_count_runs, 8, r.list_prefix, r.bool_bytes, r.source)
        if r.name == "QUAD"
        else r
        for r in hm.RECIPES
    )
    monkeypatch.setattr(hm, "RECIPES", wrong)
    assert harness_cli.recipe_source_failures()


# Verifies: TST-006, API-012
def test_decimal_matches_the_crates_conversion_cases() -> None:
    cases = dict(hm.DECIMAL_CASES)
    assert hm.decimal(cases["ZERO"]) == str(0)
    assert hm.decimal(cases["ONE-SHIFTED"]) == str(1 << 8)
    assert hm.decimal(cases["U32-MAX"]) == str((1 << 32) - 1)
    assert hm.decimal(cases["U64-MAX"]) == str(hm.MASK64)
    assert hm.decimal(cases["SHA256-EMPTY"]) == str(int(hashlib.sha256(b"").hexdigest(), 16))


# Verifies: TST-006, API-012
def test_inputs_match_references(monkeypatch: pytest.MonkeyPatch) -> None:
    assert harness_cli.input_failures() == []
    monkeypatch.setattr(hm, "SPLITMIX_GAMMA", hm.SPLITMIX_GAMMA ^ 2)
    assert harness_cli.input_failures()


#: The registered case ids (3.1b registers one row per id), by outcome.
ACCEPTED_IDS = frozenset(
    [
        "HEX-ONE",
        "HEX-SHORT",
        "HEX-NEG",
        "HEX-ZERO",
        "HEX-NEG-ZERO",
        "HEX-MIN-SUB",
        "HEX-MAX-SUB",
        "HEX-MIN-NORMAL",
        "HEX-MAX",
        "RAW-POS-INF",
        "RAW-NEG-INF",
        "RAW-QNAN",
        "RAW-NAN-PAYLOAD",
        "RAW-NEG-ZERO",
        "U64-ONE-DIGIT",
        "U64-SIXTEEN",
        "U64-MAX",
        "U128-ONE-DIGIT",
        "U128-MAX",
        "DEC-ZERO",
        "DEC-U64-MAX",
        "DEC-I64-MIN",
        "DEC-I64-MAX",
        "DEC-I128-MIN",
        "REAL-PLAIN",
        "REAL-INT",
        "REAL-EXP-LOWER",
        "REAL-EXP-UPPER",
        "LIST-SINGLE",
        "LIST-PAIRS",
        "WORDS-TWO",
    ]
)
REJECTED_IDS = frozenset(
    [
        "HEX-WIDE",
        "HEX-EXP-HIGH",
        "HEX-EXP-LOW",
        "HEX-SUB-ZERO",
        "HEX-INF",
        "HEX-NAN",
        "HEX-UPPER-P",
        "HEX-UPPER-DIGIT",
        "HEX-EXP-LEADING-ZERO",
        "HEX-NO-SIGN",
        "HEX-EXP-MINUS-ZERO",
        "RAW-SHORT",
        "RAW-UPPER",
        "RAW-NO-TAG",
        "U64-SEVENTEEN",
        "U64-PREFIX",
        "U64-EMPTY",
        "U64-UPPER",
        "U128-THIRTY-THREE",
        "DEC-U64-OVER",
        "DEC-U64-NEG",
        "DEC-LEADING-ZERO",
        "DEC-NEG-ZERO",
        "DEC-PLUS",
        "DEC-I128-OVER",
        "REAL-EXP-UNSIGNED",
        "REAL-NEG-ZERO",
        "REAL-INT-LEADING-ZERO",
        "REAL-NO-INT-PART",
        "REAL-HEX",
        "REAL-INF",
        "LIST-EMPTY",
        "LIST-TRIPLE",
        "WORDS-SHORT",
        "WORDS-DOUBLE-SPACE",
    ]
)
#: The recipes as this test reads ADR-0018's survey table: (names count runs, size bytes, list
#: length prefix, bool bytes); independent of the model's table.
EXPECTED_RECIPES: dict[str, tuple[bool, int | None, bool | None, int | None]] = {
    "FIXED": (True, None, None, None),
    "ORACLE": (True, None, None, None),
    "REAL": (False, None, None, 1),
    "SPECIAL": (False, None, None, None),
    "ROOTS": (False, None, None, None),
    "QUAD": (False, 4, None, None),
    "LSQ": (True, 8, False, None),
    "ODE": (True, 8, False, 4),
    "DUAL": (True, 8, False, None),
    "FFT": (True, 8, True, None),
    "RNG": (True, 8, True, None),
}


# Verifies: TST-006, API-012
def test_case_and_recipe_counts_and_ids_are_pinned() -> None:
    accepted = {c.name for c in hm.PARSER_CASES if c.accept}
    rejected = {c.name for c in hm.PARSER_CASES if not c.accept}
    assert accepted == ACCEPTED_IDS
    assert rejected == REJECTED_IDS
    assert len(hm.PARSER_CASES) == len(ACCEPTED_IDS) + len(REJECTED_IDS)
    got = {
        r.name: (r.names_count_runs, r.size_bytes, r.list_prefix, r.bool_bytes) for r in hm.RECIPES
    }
    assert got == EXPECTED_RECIPES
    assert len(hm.RECIPES) == len(EXPECTED_RECIPES)


def _canonical(bits: int) -> bytes:
    x = struct.unpack("<d", struct.pack("<Q", bits))[0]
    return struct.pack("<d", math.nan) if math.isnan(x) else struct.pack("<Q", bits)


def _expected_primitive_bytes() -> dict[str, bytes]:
    """Build each primitive sample's bytes with struct, from the amendment's sample scripts."""
    i128 = (0, 1, -1, -(1 << 127), (1 << 127) - 1)
    return {
        "BYTES": b"" + b"\x00" + b"\xff\x01",
        "TEXT": b"" + b"run" + "\u00b5s \u2212 \u00e9".encode("utf-8"),
        "U8": struct.pack("<BBB", 0, 1, 0xFF),
        "U32": struct.pack("<III", 0, 1, 0xFFFF_FFFF),
        "U64": struct.pack("<QQQ", 0, 1, hm.MASK64),
        "I128": b"".join(v.to_bytes(16, "little", signed=True) for v in i128),
        "U128": b"".join(v.to_bytes(16, "little") for v in (0, 1, hm.MASK128)),
        "TAG": struct.pack("<BB", 0, 1),
        "F64": b"".join(_canonical(b) for b in hm.SAMPLE_F64),
        "DD": b"".join(_canonical(b) + _canonical(b ^ 1 << 63) for b in hm.SAMPLE_F64),
    }


# Verifies: TST-006, API-012
def test_primitive_sample_digests_equal_struct_built_bytes() -> None:
    samples = hm.primitive_samples()
    expected = _expected_primitive_bytes()
    assert set(samples) == set(expected)
    for name, b in expected.items():
        sha, dec, runs = samples[name]
        assert sha == hashlib.sha256(b).hexdigest(), name
        assert dec == str(int.from_bytes(hashlib.sha256(b).digest(), "big")), name
        assert runs == 0
    # the sample values cover both infinities, which pass through unchanged
    assert _bits(math.inf) in hm.SAMPLE_F64
    assert _bits(-math.inf) in hm.SAMPLE_F64


def _expected_recipe_bytes(choice: tuple[bool, int | None, bool | None, int | None]) -> bytes:
    """Build the recipe script's bytes with struct, from the test's own recipe table."""
    _, size_bytes, prefix, bool_bytes = choice
    one, nan_neg, neg_zero, pay = (_bits(1.0), hm.SAMPLE_F64[6], _bits(-0.0), hm.SAMPLE_F64[5])
    b = b"first" + _canonical(one) + _canonical(nan_neg) + _canonical(neg_zero)
    b += struct.pack("<IQ", 7, hm.MASK64) + (-1).to_bytes(16, "little", signed=True) + b"\x01"
    if size_bytes is not None:
        b += struct.pack("<I" if size_bytes == 4 else "<Q", 3)
    if bool_bytes is not None:
        fmt = "<BB" if bool_bytes == 1 else "<II"
        b += struct.pack(fmt, 1, 0)
    if prefix is not None:

        def head(n: int) -> bytes:
            return struct.pack("<Q", n) if prefix else b""

        b += head(2) + _canonical(one) + _canonical(0) + _canonical(pay) + _canonical(neg_zero)
        b += head(2) + struct.pack("<QQ", 1, hm.MASK64)
        b += head(0)
    return b + b"second" + b"Err(EmptyRange)"


# Verifies: TST-006, API-012
def test_recipe_sample_digests_equal_struct_built_bytes() -> None:
    samples = hm.recipe_samples()
    assert set(samples) == set(EXPECTED_RECIPES)
    for name, choice in EXPECTED_RECIPES.items():
        sha, _, runs = samples[name]
        assert sha == hashlib.sha256(_expected_recipe_bytes(choice)).hexdigest(), name
        assert runs == (2 if choice[0] else 0), name


# Verifies: TST-006, API-012
@pytest.mark.parametrize(
    "mode", ["harness-parsers", "harness-frames", "harness-inputs", "harness-verify"]
)
def test_modes_run_without_finding(mode: str) -> None:
    assert golden.main([mode]) == 0
