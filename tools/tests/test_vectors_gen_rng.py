# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the random-number part of ``vectors_gen`` (ROADMAP 9.1; TST-006, ADR-0016).

Independent checks of the generator: Philox4x64 against the Random123 known answers (and a planted
wrong constant or key schedule caught); the short cross-check streams against their recorded
digests; SplitMix64 against the public-domain reference's outputs and its own inverse (and a
planted wrong shift caught); the uniform conversions exact, inside their intervals, with the
interval facts recomputed from the bit counts and the real conversion code counted exhaustively
on reduced widths (a planted shift error caught); the double-double value just below 1 a pair
with hi = 1.0; Lemire's method run exhaustively through the real function and unbiased (planted
no-rejection, strict-comparison and always-accept variants caught); the octant reduction against
the plain angle; the Box-Muller model's constants equal to the registered rows, its stated bounds
recomputed here from those rows, every model run within the registered (rounded-up) bound, the
computed outputs within tail x (1 + bound u) though above the exact tail (F-8), and the sqrt(1/2)
case checked structurally (its removal caught). No numeric
literal is an expected value (TST-001): expected values come from the cited sources' data or from
independent computations.
"""

from __future__ import annotations

import argparse
import ast
import math
import re
import tomllib
from fractions import Fraction
from pathlib import Path

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import fft_vectors as fv
from vectors_gen import golden, rng_cli
from vectors_gen import rng_model as rm
from vectors_gen import rng_vectors as rv

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"


def _row(name: str) -> dict[str, object]:
    for f in ("elementary-functions.toml", "real-backends.toml"):
        data = tomllib.loads((VECTORS / f).read_text(encoding="utf-8"))
        for rows in data.values():
            if isinstance(rows, list):
                for r in rows:
                    if r.get("id") == name:
                        return dict(r)
    raise KeyError(name)


def _tol(name: str) -> float:
    tol = _row(name)["tolerance"]
    assert isinstance(tol, dict)
    return float(tol["abs"])


# Verifies: TST-006, NUM-042
def test_philox_reproduces_every_known_answer() -> None:
    assert len(rm.KAT) == 6
    assert {k.rounds for k in rm.KAT} == {7, 10}
    assert rm.kat_failures() == []


# Verifies: TST-006, NUM-042
@pytest.mark.parametrize("attr", ["PHILOX_M0", "PHILOX_M1", "PHILOX_W0", "PHILOX_W1"])
def test_planted_wrong_philox_constant_is_caught(
    attr: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rm, attr, getattr(rm, attr) ^ 1 << 17)
    assert rm.kat_failures()


# Verifies: TST-006, NUM-042
def test_key_bump_before_every_round_but_the_first() -> None:
    # Bumping before the first round too (R bumps) fails the known answers.
    def bumped(counter: list[int], key: list[int], rounds: int) -> list[int]:
        k = [(key[0] + rm.PHILOX_W0) & rm.MASK64, (key[1] + rm.PHILOX_W1) & rm.MASK64]
        return rm.philox4x64(counter, k, rounds)

    assert any(tuple(bumped(list(k.counter), list(k.key), k.rounds)) != k.expected for k in rm.KAT)


# Verifies: TST-006, NUM-042, NUM-043
@pytest.mark.parametrize("case", [c for c in rm.STREAM_CASES if c.small], ids=lambda c: c.name)
def test_short_cross_check_streams_match_their_recorded_digests(case: rm.StreamCase) -> None:
    assert rm.stream_case_sha256(case) == case.sha256


# Verifies: TST-006, NUM-043
def test_counter_carries_across_all_words_and_wraps() -> None:
    top = rm.MASK64
    assert rm.counter_add([top, 0, 0, 0], 1) == [0, 1, 0, 0]
    assert rm.counter_add([top, top, 0, 0], 1) == [0, 0, 1, 0]
    assert rm.counter_add([top, top, top, 0], 1) == [0, 0, 0, 1]
    assert rm.counter_add([top] * 4, 1) == [0] * 4
    words = list(rm.stream_words((7, 8), [top - 1, top, top, top], 3))
    assert words[8:] == rm.philox4x64([0, 0, 0, 0], (7, 8))


# Verifies: TST-006, NUM-042
def test_splitmix_reproduces_the_reference_and_inverts() -> None:
    assert rm.splitmix_failures(256) == []
    # S(x) = 0 exactly when x + gamma = 0 mod 2^64.
    assert rm.splitmix_s((-rm.SPLITMIX_GAMMA) & rm.MASK64) == 0


# Verifies: TST-006, NUM-042
def test_planted_wrong_splitmix_shift_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rm, "SPLITMIX_SHIFTS", (33, 33, 33))
    assert rm.splitmix_failures(16)


# Verifies: TST-006, API-011
def test_key_from_seed_is_the_pair_of_s_images() -> None:
    for seed, stream in ((0, 0), (1, 2), (rm.MASK64, 5)):
        assert rm.key_from_seed(seed, stream) == (rm.splitmix_s(seed), rm.splitmix_s(stream))
    # Injective on a sample: distinct pairs give distinct keys (S is a bijection).
    keys = {rm.key_from_seed(a, b) for a in range(64) for b in range(64)}
    assert len(keys) == 64 * 64


# Verifies: TST-006, NUM-042
@pytest.mark.parametrize("backend", list(rm.BITS))
@pytest.mark.parametrize("interval", rm.INTERVALS)
def test_interval_facts_follow_from_the_bit_counts(backend: str, interval: str) -> None:
    p = rm.BITS[backend]
    count, lo, hi = rm.interval_facts(backend, interval)
    grid = Fraction(1, 2**p)
    if interval == "co":
        assert (count, lo, hi) == (2**p, Fraction(0), 1 - grid)
    elif interval == "oc":
        assert (count, lo, hi) == (2**p, grid, Fraction(1))
    else:
        assert (count, lo, hi) == (2 ** (p - 1), grid, 1 - grid)
    words = 1 if backend == "F64" else 2
    assert rm.preimage_count(backend, interval) * count == 2 ** (64 * words)


# Verifies: TST-006, NUM-042
def test_conversions_are_exact_and_inside_their_intervals() -> None:
    assert rm.conversion_failures(256) == []
    assert rm.reduced_preimage_failures() == []


# Verifies: TST-006, NUM-042
def test_open_interval_largest_f64_value_is_below_one() -> None:
    u = rm.uniform("F64", "oo", [rm.MASK64])
    assert u < 1
    assert float(u) < 1.0
    assert Fraction(float(u)) == u


# Verifies: TST-006, NUM-042
def test_double_double_just_below_one_has_hi_one_and_negative_lo() -> None:
    s, t = rm.dd_near_one()
    assert s == 1.0
    assert t < 0
    assert Fraction(s) + Fraction(t) == 1 - Fraction(1, 2**106)
    # Every open-interval double-double value lies strictly inside (0, 1) on the full pair.
    for w in ([rm.MASK64, rm.MASK64], [0, 0]):
        s, t = rm.uniform_dd_pair("oo", w)
        assert 0 < Fraction(s) + Fraction(t) < 1


# Verifies: TST-006, NUM-042
def test_lemire_is_exhaustively_unbiased_on_8_bit_words() -> None:
    assert rm.lemire_exhaustive_failures(8, range(1, 256)) == []


# Verifies: TST-006, NUM-042
def test_lemire_thresholds_are_two_to_the_l_mod_s() -> None:
    for s in rm.LEMIRE_SIZES_64:
        assert rm.lemire_threshold(s) == (2**64) % s
    with pytest.raises(ValueError, match="outside"):
        rm.lemire_threshold(0)


# Verifies: TST-006, NUM-042
def test_planted_no_rejection_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # A zero threshold accepts every word: the bias of plain multiplication is counted.
    monkeypatch.setattr(rm, "lemire_threshold", lambda s, bits=64: 0)
    assert rm.lemire_exhaustive_failures(8, range(1, 256))


# Verifies: TST-006, NUM-042
def test_exhaustive_count_runs_the_real_lemire(monkeypatch: pytest.MonkeyPatch) -> None:
    # A strict comparison (accept only above the threshold) rejects too many words.
    def strict(words, s, bits=64):  # type: ignore[no-untyped-def]
        t = rm.lemire_threshold(s, bits)
        used = 0
        while True:
            x = next(words)
            used += 1
            m = x * s
            if (m & ((1 << bits) - 1)) > t:
                return m >> bits, used

    monkeypatch.setattr(rm, "lemire", strict)
    assert rm.lemire_exhaustive_failures(8, range(1, 256))
    monkeypatch.setattr(rm, "lemire", lambda words, s, bits=64: ((next(words) * s) >> bits, 1))
    assert rm.lemire_exhaustive_failures(8, range(1, 256))


# Verifies: TST-006, NUM-042
def test_lemire_consumes_words_until_accepted() -> None:
    t = rm.lemire_threshold(3, 8)
    rejected = next(x for x in range(256) if (x * 3) % 256 < t)
    value, used = rm.lemire(iter([rejected, 200]), 3, 8)
    assert used == 2
    assert value == (200 * 3) >> 8


# Verifies: TST-006, NUM-042
def test_octant_reduction_recovers_the_angle() -> None:
    with mp.workprec(200):
        for j in [0, 1, 2**105, 2**103, 3 * 2**103 - 1, 2**106 - 1, 7 * 2**103 + 5]:
            q, num, k = rm.octant(j, 106)
            phi = mpf(num) / mpf(2) ** k
            f = phi if q % 2 == 0 else 1 - phi
            assert (
                abs((q + f) * mpmath.pi / 4 - 2 * mpmath.pi * mpf(j) / mpf(2) ** 106)
                < mpf(2) ** -190
            )
            assert 0 <= phi <= 1


# Verifies: TST-006, NUM-042
def test_reference_has_exact_zeros_at_quarter_turns() -> None:
    for quarter in range(4):
        z1, z2 = rm.box_muller_reference(Fraction(1, 2), Fraction(quarter, 4))
        assert (z1 == 0) != (z2 == 0)


# Verifies: TST-006, NUM-042
def test_model_constants_are_the_registered_rows() -> None:
    assert _tol("REAL-F64-LN-ULP") == rm.F64_LN_ULP
    assert _tol("REAL-F64-SQRT-ULP") * 2 <= 1  # correctly rounded: the model rounds sqrt once
    assert _tol("REAL-DD-LN-REL-ERR") == rm.DD_LN
    assert _tol("REAL-DD-SQRT-REL-ERR") == rm.DD_SQRT
    assert _tol("REAL-DD-MUL-REL-ERR") == rm.DD_MUL
    assert _tol("REAL-DD-SIN-SMALL-REL-ERR") == rm.DD_SIN_SMALL
    assert _tol("REAL-DD-COS-ABS-ERR") == rm.DD_COS_ABS
    pi = _row("REAL-DD-SIN-SMALL-REL-ERR")["quantity"]
    assert isinstance(pi, str)
    assert "pi/4" in pi


def _crate_pi_dd() -> mpf:
    """The crate's DoubleDouble::PI (binary64 pi plus its low word), read from dd.rs."""
    src = (VECTORS.parents[1] / "crates" / "ferro-fidelity-real" / "src" / "dd.rs").read_text(
        encoding="utf-8"
    )
    m = re.search(
        r"const PI: Self = Self::from_normalized\(core::f64::consts::PI, ([0-9._e-]+)\)", src
    )
    assert m is not None
    return mpf(math.pi) + mpf(float(m.group(1).replace("_", "")))


def _independent_bound(backend: str) -> mpf:
    """The stated bound recomputed from its definition and the registered rows."""
    with mp.workprec(300):
        u, u2 = mpf(2) ** -53, mpf(2) ** -106
        pi_dd = _crate_pi_dd()
        eps_theta = (1 + abs(pi_dd - mpmath.pi) / mpmath.pi) * (
            1 + _tol("REAL-DD-MUL-REL-ERR") * u2
        ) - 1
        trig = max(
            eps_theta + _tol("REAL-DD-SIN-SMALL-REL-ERR") * u2,
            eps_theta * mpmath.pi / 4
            + _tol("REAL-DD-COS-ABS-ERR") * u2 / mpmath.cos(mpmath.pi / 4),
        )
        if backend == "F64":
            e_ln = 2 * u * _tol("REAL-F64-LN-ULP")
            r = max(mpmath.sqrt(1 + e_ln) * (1 + u) - 1, 1 - mpmath.sqrt(1 - e_ln) * (1 - u))
            total = (1 + r) * (1 + trig) * (1 + u) * (1 + u) - 1
            return total / u
        e_ln = _tol("REAL-DD-LN-REL-ERR") * u2
        e_sq = _tol("REAL-DD-SQRT-REL-ERR") * u2
        r = max(mpmath.sqrt(1 + e_ln) * (1 + e_sq) - 1, 1 - mpmath.sqrt(1 - e_ln) * (1 - e_sq))
        total = (1 + r) * (1 + trig) * (1 + _tol("REAL-DD-MUL-REL-ERR") * u2) - 1
        return total / u2


# Verifies: TST-006, NUM-042
@pytest.mark.parametrize("backend", ["F64", "DD"])
def test_stated_bound_equals_its_definition(backend: str) -> None:
    assert abs(rm.stated_bound(backend) - _independent_bound(backend)) < mpf(2) ** -150


# Verifies: TST-006, NUM-042
@pytest.mark.parametrize("backend", ["F64", "DD"])
def test_tail_bound_is_sqrt_minus_two_ln_smallest_u1(backend: str) -> None:
    expected = math.sqrt(-2 * math.log(2.0 ** -rm.BITS[backend]))
    assert abs(float(rm.tail_bound(backend)) - expected) <= 4 * math.ulp(expected)


# Verifies: TST-006, NUM-042
@pytest.mark.parametrize("backend", ["F64", "DD"])
def test_box_muller_model_within_the_stated_bound(backend: str) -> None:
    res = rm.box_muller_measure(backend, 8)
    bound = rm.stated_bound(backend)
    assert res.cr <= res.worst <= rm.registered_bound(backend)
    assert bound <= rm.registered_bound(backend) <= bound * (1 + mpf("1e-7"))
    # Computed outputs may exceed the exact tail (F-8), but not tail x (1 + bound u).
    assert res.largest_ref <= rm.tail_bound(backend)
    assert res.largest_z <= rm.computed_tail_bound(backend)
    assert res.patterns == len(rm.sign_patterns(backend))


# Verifies: TST-006, NUM-042
def test_planted_octant_map_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = list(rm.OCTANT_MAP)
    wrong[2] = wrong[1]
    monkeypatch.setattr(rm, "OCTANT_MAP", tuple(wrong))
    res = rm.box_muller_measure("F64", 4)
    assert res.worst > rm.stated_bound("F64")


# Verifies: TST-006, NUM-042
def test_odd_multiples_of_pi_over_4_use_the_sqrt_half_case() -> None:
    # pi_DD exceeds pi, so (pi_DD / 4) phi with phi = 1 would leave the small-sine row's domain
    # (x <= pi/4); the model returns the correctly rounded sqrt(1/2) there (finding F-2).
    with mp.workprec(300):
        pi_dd = mpf(rm.PI_DD.numerator) / rm.PI_DD.denominator
        assert pi_dd / 4 > mpmath.pi / 4
        half = mpmath.sqrt(mpf(1) / 2)
    for q in (1, 3, 5, 7):
        s, c = rm._trig_dd(q, 1 << 103, 103, rm.Signs())
        with mp.workprec(300):
            assert abs(s) == abs(c)
        with mp.workprec(106):
            assert abs(s) == +half


# Verifies: TST-006, NUM-042, NUM-043
def test_verify_small_has_no_finding() -> None:
    args = argparse.Namespace(cmd="rng-verify", small=True, numpy=False)
    assert rng_cli.run(args, golden.source_sha256()) == []


# Verifies: TST-006
def test_source_hash_covers_the_rng_modules() -> None:
    names = {p.name for p in golden.PACKAGE_DIR.glob("*.py")}
    assert {"rng_model.py", "rng_cli.py"} <= names


# Verifies: TST-006, NUM-042
def test_computed_f64_tail_exceeds_the_exact_tail() -> None:
    # Finding F-8: binary64 sqrt(-2 ln 2^-53) rounds above the exact tail, so a row
    # "|z| <= sqrt(-2 ln 2^-p)" would fail on computed output.
    with mp.workprec(300):
        computed = mpf(math.sqrt(-2 * math.log(2.0**-53)))
        assert computed > rm.tail_bound("F64")
        assert computed <= rm.computed_tail_bound("F64")


# Verifies: TST-006, NUM-042
def test_planted_conversion_shift_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    real = rm.uniform_numerator

    def wrong(backend, interval, words, word_bits=64, bits=None):  # type: ignore[no-untyped-def]
        n, e = real(backend, interval, words, word_bits, bits)
        if interval == "oo":  # the open interval drawing all bits, not one fewer
            n2, _ = real(backend, "co", words, word_bits, bits)
            n = 2 * n2 + 1
        return n, e

    monkeypatch.setattr(rm, "uniform_numerator", wrong)
    assert rm.reduced_preimage_failures()


# Verifies: TST-006, NUM-042
def test_sqrt_half_structural_check_passes_and_catches_its_removal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert rm.sqrt_half_failures() == []
    real = rm._trig_dd_at

    def no_case(q, num, k, sg):  # type: ignore[no-untyped-def]
        if num == (1 << k):
            num -= 1  # what an implementation without the case would see near pi/4
        return real(q, num, k, sg)

    monkeypatch.setattr(rm, "_trig_dd_at", no_case)
    assert rm.sqrt_half_failures()


# ---------------------------------------------------------------------------------- ROADMAP 9.2
def _rng_rows() -> dict[str, dict[str, object]]:
    data = tomllib.loads((VECTORS / "rng.toml").read_text(encoding="utf-8"))
    return {str(r["id"]): r for r in data["vector"]}


def _row_tol(row: dict[str, object], key: str = "abs") -> float:
    tol = row["tolerance"]
    assert isinstance(tol, dict)
    return float(tol[key])


# Verifies: TST-002, NUM-042, NUM-043, API-011
def test_rng_toml_specification_rows_regenerate() -> None:
    """The rows that need no model run are regenerated exactly (the rest by rng-vectors-verify)."""
    rows = _rng_rows()
    for row in rv.spec_rows():
        assert rows[row["id"]] == row, row["id"]


# Verifies: TST-002, NUM-042
def test_rng_toml_records_the_current_model() -> None:
    sha = rv.model_sha256()
    computed = [r for r in _rng_rows().values() if "Computed with" in str(r["source"])]
    assert computed
    for r in computed:
        assert sha in str(r["source"]), r["id"]


# Verifies: TST-002, NUM-042
def test_rng_kat_rows_are_the_transcribed_records() -> None:
    """Each known-answer row's value is its record's four words, word 0 most significant."""
    rows = _rng_rows()
    for k in rm.KAT:
        row = rows[f"RNG-PHILOX4X64-R{k.rounds}-KAT-L{k.line}"]
        v = int(str(row["value"]))
        words = tuple((v >> (64 * (3 - i))) & rm.MASK64 for i in range(4))
        assert words == k.expected
        assert tuple(rm.philox4x64(k.counter, k.key, k.rounds)) == words
        assert rm.KAT_SHA256 in str(row["source"])


# Verifies: TST-002, NUM-042, NUM-043
def test_rng_stream_rows_are_the_numpy_checked_digests() -> None:
    rows = _rng_rows()
    for case in rm.STREAM_CASES:
        row = rows[f"RNG-PHILOX-STREAM-{case.name.upper()}-SHA256"]
        assert int(str(row["value"])) == int(case.sha256, 16)
        assert "counter - 1" in str(row["source"])  # NumPy's convention stated (F-6)


# Verifies: TST-002, NUM-042, API-011
def test_rng_splitmix_rows_are_the_reference_outputs() -> None:
    rows = _rng_rows()
    for i, (x, first, second) in enumerate(rm.SPLITMIX_REF):
        assert int(str(rows[f"RNG-SPLITMIX-{i}-NEXT1"]["value"])) == first, x
        assert int(str(rows[f"RNG-SPLITMIX-{i}-NEXT2"]["value"])) == second, x
        assert "mix64variant13" in str(rows[f"RNG-SPLITMIX-{i}-NEXT1"]["citation"])  # F-7


# Verifies: TST-002, NUM-042
def test_rng_conversion_counts_and_extremes_recomputed() -> None:
    """Counts and extremes from the bit counts alone, not from the model's interval_facts."""
    rows = _rng_rows()
    for b, p in (("F64", 53), ("DD", 106), ("F128", 113)):
        want = {
            "CO": (1 << p, 0, (1 << p) - 1),
            "OC": (1 << p, 1, 1 << p),
            "OO": (1 << (p - 1), 1, (1 << p) - 1),
        }
        for tag, (count, lo, hi) in want.items():
            got = [int(str(rows[f"RNG-{b}-UNIFORM-{tag}-{s}"]["value"]))
                   for s in ("COUNT", "SMALLEST", "LARGEST")]  # fmt: skip
            assert got == [count, lo, hi], (b, tag)
    hi_row, lo_row = rows["RNG-DD-UNIFORM-NEAR-ONE-HI"], rows["RNG-DD-UNIFORM-NEAR-ONE-LO"]
    s, t = float(str(hi_row["value"])), float(str(lo_row["value"]))
    assert s == 1.0
    assert Fraction(s) + Fraction(t) == 1 - Fraction(1, 1 << 106)


# Verifies: TST-002, NUM-042
def test_rng_lemire_thresholds_recomputed() -> None:
    rows = _rng_rows()
    for s in rm.LEMIRE_SIZES_64:
        assert int(str(rows[f"RNG-LEMIRE-THRESHOLD-{s:X}"]["value"])) == (1 << 64) % s


# Verifies: TST-002, NUM-042
def test_rng_normal_rows_are_the_registered_bounds() -> None:
    """Bound rows equal rng_model's registered bound; the tail rows its computed tail (F-8)."""
    rows = _rng_rows()
    for b in ("F64", "DD"):
        assert _row_tol(rows[f"RNG-{b}-NORMAL-REL-BOUND"]) == float(rm.registered_bound(b))
        tail = _row_tol(rows[f"RNG-{b}-NORMAL-TAIL-BOUND"])
        assert tail == fv.up(rm.computed_tail_bound(b), 17)
        with mp.workprec(320):  # never below the computed outputs' bound (F-8)
            assert mpf(tail) >= rm.computed_tail_bound(b) > rm.tail_bound(b)
        with mp.workprec(256):
            exact = mpmath.sqrt(2 * rm.BITS[b] * mpmath.log(2))
            assert (
                abs(mpf(str(rows[f"RNG-{b}-NORMAL-EXACT-TAIL"]["value"])) - exact) < mpf(10) ** -35
            )


# Verifies: TST-006, NUM-042
def test_rng_normal_table_words_give_the_inputs() -> None:
    """The table's words convert, by the real conversion code, to its (k1, j2) uniforms."""
    for b in ("F64", "DD"):
        n = 1 if b == "F64" else 2
        for k1, j2 in rv.normal_inputs(b)[:200]:
            w = rv.normal_words(b, k1, j2)
            assert rm.uniform_numerator(b, "oc", w[:n])[0] == k1
            assert rm.uniform_numerator(b, "co", w[n:])[0] == j2


# Verifies: TST-006, NUM-042
def test_rng_normal_table_has_inputs_near_one() -> None:
    """Inputs with v = 1 - u1 below and above 2^-60 (finding F-1) and u1 = 1 (F-3)."""
    top = 1 << 106
    k1s = {k1 for k1, _ in rv.normal_inputs("DD")}
    assert top in k1s
    assert top - (1 << 45) in k1s
    assert top - (1 << 47) in k1s
    assert top - ((1 << 46) - 1) in k1s  # the largest truncation of F-1 (review of #103)
    assert top - ((1 << 46) + 1) in k1s


# Verifies: TST-006, NUM-042, API-011
def test_rng_tables_regenerate_and_check_mode_passes() -> None:
    for name in (rv.UNIFORM_TABLE, rv.INTEGER_TABLE):
        assert rv.table_findings(rv.GOLDEN_DIR / name) == []
        assert golden.main(["check", str(rv.GOLDEN_DIR / name)]) == 0


# Verifies: TST-002, NUM-042
def test_rng_dd_ln_near_one_bound_recomputed() -> None:
    """F-1: truncation of -(v + v^2/2) at the largest v below 2^-60, and the stated total."""
    trunc, total = rv.dd_ln_near_one()
    with mp.workprec(320):
        v = mpf((1 << 46) - 1) / mpf(2) ** 106
        exact = mpmath.log(1 - v)
        mine = abs(exact + v + v * v / 2) / abs(exact) * mpf(2) ** 106
        assert abs(trunc - mine) < mpf(10) ** -20
        assert mine < (v / mpf(2) ** -106) * v / 3 * 2  # about v^2/3 relative, in u^2
    assert abs(total - (_tol("REAL-DD-ADD-REL-ERR") + trunc)) < mpf(10) ** -12
    assert total < rm.DD_LN  # inside the ln row the stated bound uses


# Verifies: TST-002, API-011, NUM-043
def test_rng_stream_order_rows_cover_every_backend_and_interval() -> None:
    rows = _rng_rows()
    for b in ("F64", "DD", "F128"):
        assert f"RNG-{b}-UNIFORM-STREAM-ORDER-MISMATCHES" in rows
    for b in ("F64", "DD"):
        assert f"RNG-{b}-NORMAL-STREAM-ORDER-MISMATCHES" in rows
        assert "normal_from_words" in str(rows[f"RNG-{b}-NORMAL-REL-BOUND"]["quantity"])


# Verifies: TST-002, NUM-042
def test_rng_f1_figures_stated_as_upper_bounds_are_not_below_the_values() -> None:
    """The F-1 "at most" figures in rng.toml, ADR-0016 and NUM.md are at or above the values."""
    trunc, total = rv.dd_ln_near_one()
    note = str(_rng_rows()["RNG-DD-NORMAL-REL-BOUND"]["notes"])
    got = re.search(r"truncation at most (\S+) u\^2 .*total at most (\S+) u\^2", note)
    assert got is not None
    root = VECTORS.parents[1]
    adr = (root / "docs" / "adr" / "0016-random-numbers.md").read_text(encoding="utf-8")
    num = (root / "docs" / "requirements" / "NUM.md").read_text(encoding="utf-8")
    adr_total = re.search(r"relative error is therefore at most (\S+) u²", adr)
    num_total = re.search(r"-\(v \+ v\^2/2\), within (\S+) u\^2", num)
    assert adr_total is not None
    assert num_total is not None
    with mp.workprec(320):
        assert mpf(got.group(1)) >= trunc
        for text in (got.group(2), adr_total.group(1), num_total.group(1)):
            assert mpf(text) >= total, text


# Verifies: TST-002, API-011, NUM-043
def test_rng_words_rows_follow_from_the_bit_counts() -> None:
    """Words per uniform: the backend's bits over 64-bit words, rounded up; a pair takes two."""
    rows = _rng_rows()
    for b, p in (("F64", 53), ("DD", 106), ("F128", 113)):
        words = -(-p // 64)
        assert int(str(rows[f"RNG-{b}-UNIFORM-WORDS"]["value"])) == words, b
        if b != "F128":
            assert int(str(rows[f"RNG-{b}-NORMAL-WORDS"]["value"])) == 2 * words, b
            assert len(rv.normal_words(b, 1 << p, 0)) == 2 * words, b


# Verifies: TST-002, API-011, NUM-043
def test_rng_stream_order_rows_state_the_forward_order() -> None:
    """The word-order contract: no mismatch allowed, the stream's next words, in stream order."""
    rows = _rng_rows()
    for b in ("F64", "DD", "F128"):
        row = rows[f"RNG-{b}-UNIFORM-STREAM-ORDER-MISMATCHES"]
        text = str(row["quantity"])
        assert int(str(row["value"])) == 0
        assert _row_tol(row) == 0
        assert "uniform_from_words(interval, the next" in text
        assert "of the same stream" in text
        assert "takes the words in stream order" in text
        assert "revers" not in text
    for b in ("F64", "DD"):
        row = rows[f"RNG-{b}-NORMAL-STREAM-ORDER-MISMATCHES"]
        text = str(row["quantity"])
        assert int(str(row["value"])) == 0
        assert _row_tol(row) == 0
        assert "normal_from_words(the next" in text
        assert "u1 from the first word or words, u2 from the next" in text
        assert "revers" not in text


# Verifies: TST-002, NUM-042
def test_rng_exact_tail_tolerance_is_its_decimal_rounding() -> None:
    """The exact-tail rows: relative tolerance no wider than the last printed digit, met."""
    rows = _rng_rows()
    for b in ("F64", "DD"):
        row = rows[f"RNG-{b}-NORMAL-EXACT-TAIL"]
        text = str(row["value"])
        digits = len(text.replace(".", "").lstrip("0"))
        rel = _row_tol(row, "rel")
        with mp.workprec(320):
            assert mpf(rel) <= mpf(10) ** (1 - digits), b
            exact = mpmath.sqrt(2 * rm.BITS[b] * mpmath.log(2))
            assert abs(mpf(text) - exact) <= mpf(rel) * exact, b


# Verifies: TST-006
def test_rng_model_files_are_the_import_closure() -> None:
    """MODEL_FILES is every vectors_gen module rng_vectors imports, directly or not."""
    pkg = golden.PACKAGE_DIR

    def deps(name: str) -> set[str]:
        tree = ast.parse((pkg / name).read_text(encoding="utf-8"))
        out: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = node.module or ""
            if mod == "vectors_gen":
                out |= {f"{a.name}.py" for a in node.names}
            elif mod.startswith("vectors_gen."):
                out.add(f"{mod.split('.')[1]}.py")
        return out

    seen: set[str] = set()
    todo = ["rng_vectors.py"]
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo += sorted(deps(name))
    assert seen == set(rv.MODEL_FILES)


# Verifies: TST-006, NUM-042
def test_rng_table_shapes_are_the_adr_s() -> None:
    """Draws and seeded tuples as ADR-0016 states them, and the committed tables of that size."""
    root = VECTORS.parents[1]
    adr = (root / "docs" / "adr" / "0016-random-numbers.md").read_text(encoding="utf-8")
    draws = re.search(r"(\d+) draws for each of ten sizes", adr)
    seeded = re.search(r"the boundary words and (\d+) seeded word tuples per backend", adr)
    assert draws is not None
    assert seeded is not None
    assert int(draws.group(1)) == rv.INTEGER_DRAWS
    assert int(seeded.group(1)) == rv.UNIFORM_SEEDED

    def data_lines(name: str) -> int:
        lines = (rv.GOLDEN_DIR / name).read_text(encoding="utf-8").splitlines()
        return sum(1 for ln in lines if ln and not ln.startswith("#")) - 1  # less the header

    assert data_lines(rv.INTEGER_TABLE) == len(rm.LEMIRE_SIZES_64) * int(draws.group(1))
    want = sum(len(rm.INTERVALS) * (len(rm.boundary_words(b)) + int(seeded.group(1)))
               for b in rm.BITS)  # fmt: skip
    assert data_lines(rv.UNIFORM_TABLE) == want
