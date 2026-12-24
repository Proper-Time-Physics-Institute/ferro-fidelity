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


def _bits(x: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", x))[0])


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
    assert all(hm.check_decimal_real(c) == c for c in upper)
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
    payload = hm.CANONICAL_NAN | 1
    assert frame("f64", (payload,)) == sha(struct.pack("<d", math.nan))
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
    assert hm.decimal(cases["U64-MAX"]) == str(hm.MASK64)
    assert hm.decimal(cases["SHA256-EMPTY"]) == str(int(hashlib.sha256(b"").hexdigest(), 16))


# Verifies: TST-006, API-012
def test_inputs_match_references(monkeypatch: pytest.MonkeyPatch) -> None:
    assert harness_cli.input_failures() == []
    monkeypatch.setattr(hm, "SPLITMIX_GAMMA", hm.SPLITMIX_GAMMA ^ 2)
    assert harness_cli.input_failures()


# Verifies: TST-006, API-012
def test_samples_are_deterministic() -> None:
    assert hm.primitive_samples() == hm.primitive_samples()
    assert hm.recipe_samples() == hm.recipe_samples()
    assert len(hm.recipe_samples()) == len(hm.RECIPES)


# Verifies: TST-006, API-012
@pytest.mark.parametrize(
    "mode", ["harness-parsers", "harness-frames", "harness-inputs", "harness-verify"]
)
def test_modes_run_without_finding(mode: str) -> None:
    assert golden.main([mode]) == 0
