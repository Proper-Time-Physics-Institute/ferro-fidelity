# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the statistical-battery part of ``vectors_gen`` (ROADMAP 12.1; TST-008, ADR-0017).

Independent checks of the battery model:

* Every closed-form null (binomial, collision occupancy, GF(2) rank, Rueppel's linear-complexity
  count, gap lengths, walk final position and maximum excursion) agrees with exhaustive
  enumeration, and a planted error in each is caught.
* The registered double-double bounds the model uses equal their rows in tests/vectors.
* The B1 log-space tails agree with mpmath's incomplete gamma and exact sums, and with closed
  forms recomputed here; odd nu and ln-domain violations are refused.
* The NIST SP 800-22 worked examples reproduce their printed raw counts and values (a planted
  wrong count is caught), and the floor reading of the cumulative-sums bounds misses the printed
  value (finding F-5).
* Every progressive size satisfies its validity conditions with even nu, and the calibration
  quantile is the exact binomial quantile.
* The seeds are disjoint, LSB-first packing round-trips, and at 2^16 bytes every canary fails
  while Philox4x64-10 does not.

No numeric literal is an expected value (TST-001): expected values come from the cited sources'
data or from independent computations.
"""

from __future__ import annotations

import argparse
import itertools
import math
import tomllib
from fractions import Fraction
from pathlib import Path

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import battery_cli, golden
from vectors_gen import battery_model as bm

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"


def _tol(name: str) -> float:
    for f in ("real-backends.toml", "special-functions.toml"):
        data = tomllib.loads((VECTORS / f).read_text(encoding="utf-8"))
        for rows in data.values():
            if isinstance(rows, list):
                for r in rows:
                    if r.get("id") == name:
                        return float(r["tolerance"]["abs"])
    raise KeyError(name)


# Verifies: TST-006, NUM-044
def test_bounds_equal_their_registered_rows() -> None:
    values = (bm.DD_EXP, bm.DD_LN, bm.DD_ADD, bm.DD_MUL, bm.DD_LNGAMMA)
    assert {name: _tol(name) for name in bm.BOUND_ROWS} == dict(
        zip(bm.BOUND_ROWS, values, strict=True)
    )


# Verifies: TST-008
def test_every_null_agrees_with_enumeration() -> None:
    assert bm.null_failures() == []


# Verifies: TST-008
@pytest.mark.parametrize(
    ("name", "wrong"),
    [
        ("gf2_rank_prob", lambda rows, cols, r: Fraction(1, (1 << r) + 1)),
        ("lc_count", lambda n, lc: 1 << min(2 * lc, 2 * (n - lc))),
        ("occupancy", lambda n, k: [Fraction(1, n + 1)] * (n + 1)),
        ("walk_reflection_max", lambda length, z: Fraction(z, length + 1)),
    ],
)
def test_planted_wrong_null_is_caught(
    name: str, wrong: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, name, wrong)
    assert bm.null_failures()


# Verifies: TST-008
def test_rank_classes_3x3_by_direct_count() -> None:
    # Count the rank of every 3 x 3 binary matrix here, by determinant and row checks.
    def rank3(m: int) -> int:
        rows = [(m >> (3 * i)) & 7 for i in range(3)]
        if not any(rows):
            return 0
        span = {0}
        for r in rows:
            span |= {s ^ r for s in span}
        return len(span).bit_length() - 1

    counts = [0, 0, 0, 0]
    for m in range(1 << 9):
        counts[rank3(m)] += 1
    total = 1 << 9
    want = [
        Fraction(counts[3], total),
        Fraction(counts[2], total),
        Fraction(counts[0] + counts[1], total),
    ]
    assert bm.rank_classes(3, 3) == want


# Verifies: TST-008
def test_linear_complexity_classes_tend_to_nists_limits() -> None:
    # The finite-M class probabilities are close to NIST's printed limiting values (section 3.10),
    # but not equal to them.
    probs = bm.lc_class_probs(bm.LC_BLOCK)
    assert probs != list(bm.NIST_LC_PI)
    assert all(abs(p - q) < Fraction(1, 10**5) for p, q in zip(probs, bm.NIST_LC_PI, strict=True))


# Verifies: NUM-044
def test_tails_agree_with_mpmath() -> None:
    found, rows = bm.tail_failures()
    assert found == []
    assert all(status == "ok" for _, status, *_ in rows)


# Verifies: NUM-044
def test_tails_against_closed_forms() -> None:
    with mp.workprec(bm.REF_BITS):
        # Q(2, x) = e^(-x/2) and Q(4, x) = e^(-x/2)(1 + x/2).
        for x in (Fraction(3), Fraction(91, 7)):
            xv = mpf(x.numerator) / x.denominator
            assert abs(bm.chi2_right(2, x).ln_p + xv / 2) < mpf(2) ** -200
            want = -xv / 2 + mpmath.log(1 + xv / 2)
            assert abs(bm.chi2_right(4, x).ln_p - want) < mpf(2) ** -200
        # Poisson(lam): P(X <= 0) = e^-lam; P(X >= 1) = 1 - e^-lam.
        lam = Fraction(5, 2)
        lv = mpf(5) / 2
        assert abs(bm.poisson_left(lam, 0).ln_p + lv) < mpf(2) ** -200
        assert abs(bm.poisson_right(lam, 1).ln_p - mpmath.log(-mpmath.expm1(-lv))) < mpf(2) ** -100
        # Binomial(n, 1/2): P(X >= n) = 2^-n.
        assert abs(bm.binomial_right(40, 40).ln_p + 40 * mpmath.log(2)) < mpf(2) ** -200


# Verifies: NUM-044
def test_odd_nu_and_ln_domain_are_refused() -> None:
    with pytest.raises(ValueError, match="odd"):
        bm.chi2_right(3, Fraction(1))
    with pytest.raises(ValueError, match="domain"):
        bm.chi2_right(2, Fraction(2, 1) + Fraction(1, 1 << 62))  # x/2 within 2^-60 of 1
    with pytest.raises(ValueError, match="domain"):
        bm.poisson_right(Fraction(1, 1 << 600), 1)


# Verifies: NUM-044
def test_stated_bound_grows_with_terms() -> None:
    with mp.workprec(bm.REF_BITS):
        small = bm.ln_p_bound(bm.chi2_right(4, Fraction(10)))
        large = bm.ln_p_bound(bm.chi2_right(256, Fraction(10)))
    assert 0 < small < large


# Verifies: TST-008
def test_nist_examples_reproduce_the_printed_values() -> None:
    _, found = bm.nist_lines()
    assert found == []


# Verifies: TST-008
def test_planted_wrong_nist_count_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    ex = bm.NIST_EXAMPLES[0]
    wrong = bm.NistExample(ex.section, ex.test, ex.eps, ex.params, (ex.counts[0] + 2,), ex.printed)
    monkeypatch.setattr(bm, "NIST_EXAMPLES", (wrong, *bm.NIST_EXAMPLES[1:]))
    _, found = bm.nist_lines()
    assert found


# Verifies: TST-008
def test_cusum_floor_reading_misses_the_printed_value() -> None:
    ex = next(e for e in bm.NIST_EXAMPLES if e.section == "2.13.4")
    n = len(ex.eps)
    with mp.workprec(bm.REF_BITS):
        z, p = bm.NistRef.cusum(ex.eps, 0)
        sq = mpmath.sqrt(n)
        floor_p = mpf(1)
        top = math.floor(Fraction(n, z) - 1) // 4 + 1
        for k in range(math.floor(Fraction(-n, z) + 1) // 4, top):
            floor_p -= mpmath.ncdf((4 * k + 1) * z / sq) - mpmath.ncdf((4 * k - 1) * z / sq)
        for k in range(math.floor(Fraction(-n, z) - 3) // 4, top):
            floor_p += mpmath.ncdf((4 * k + 3) * z / sq) - mpmath.ncdf((4 * k + 1) * z / sq)
    printed = mpf(ex.printed[0])
    assert abs(floor_p - printed) > abs(p - printed)
    assert not bm._matches(floor_p, ex.printed[0], ex.section)


# Verifies: TST-008, NUM-044
def test_every_size_is_valid_with_even_nu() -> None:
    _, found = bm.size_lines()
    assert found == []
    for fam in bm.FAMILIES:
        for e in bm.SIZE_EXPS:
            p = bm.size_params(fam, e)
            assert p.nu is None or p.nu % 2 == 0
            assert p.bytes_read <= 1 << e
    assert set(bm.CI_SIZE_EXPS) <= set(bm.SIZE_EXPS)


# Verifies: TST-008
def test_calibration_quantile_is_the_exact_binomial_quantile() -> None:
    k_c, p, q = bm.calibration()
    assert p == min(Fraction(1), k_c * Fraction(1, 10**4))

    def cdf(x: int) -> Fraction:
        return sum(
            (math.comb(bm.CAL_KEYS, i) * p**i * (1 - p) ** (bm.CAL_KEYS - i) for i in range(x + 1)),
            Fraction(0),
        )

    assert cdf(q) >= 1 - bm.CAL_LEVEL
    assert q == 0 or cdf(q - 1) < 1 - bm.CAL_LEVEL


# Verifies: TST-008
def test_seeds_are_disjoint_and_keys_distinct() -> None:
    assert bm.key_failures() == []


# Verifies: TST-008
def test_pack_lsb_round_trips() -> None:
    values = [w & ((1 << 31) - 1) for w in itertools.islice(bm.philox_words(10), 64)]
    words = list(bm.pack_lsb(iter(values), 31))
    stream = sum(w << (64 * i) for i, w in enumerate(words))
    unpacked = [(stream >> (31 * i)) & 0x7FFFFFFF for i in range(len(words) * 64 // 31)]
    assert unpacked == values[: len(unpacked)]


# Verifies: TST-008
def test_every_canary_fails_and_the_control_does_not() -> None:
    lines, found = bm.canary_lines(16)
    assert found == []
    by_name = dict(zip(bm.CANARIES, lines, strict=True))
    assert "not caught" in by_name["philox-10"]
    assert all("-> fails" in line for name, line in by_name.items() if name != "philox-10")


# Verifies: TST-006
def test_cli_mode_runs() -> None:
    parser = golden.build_parser()
    args = parser.parse_args(["battery-nist"])
    assert isinstance(args, argparse.Namespace)
    assert battery_cli.run(args, "0" * 64) == []
    assert list(itertools.islice(bm.counter_words(), 3)) == [0, 1, 2]
