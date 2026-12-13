# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the fixed-point golden table ``fixed_point`` (TST-006, ADR-0007).

The rounding definitions are checked on every rational with a small denominator against a third,
brute-force formulation (the nearest integers by search), and the two formulations the generator
uses are checked against each other on the same grid. No numeric literal is an expected value
(TST-001): expected results are computed from the definitions.
"""

from __future__ import annotations

import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from vectors_gen import fixed_point as fp
from vectors_gen import golden

TOOLS = Path(__file__).resolve().parent.parent
GRID_DEN = 16  # denominators 1..16
GRID_NUM = 40  # numerators -40..40


def grid() -> list[Fraction]:
    return sorted(
        {Fraction(n, d) for d in range(1, GRID_DEN + 1) for n in range(-GRID_NUM, GRID_NUM + 1)}
    )


def brute(t: Fraction, mode: str) -> int:
    """``R(t)`` by search: the candidates are the integers at distance below one from ``t``."""
    cands = [c for c in range(math.floor(t) - 1, math.ceil(t) + 2) if abs(c - t) < 1]
    if mode == "floor":
        return max(c for c in cands if c <= t)
    if mode == "trunc":
        return (
            max((c for c in cands if c <= t), key=abs)
            if t >= 0
            else min((c for c in cands if c >= t), key=abs)
        )
    best = min(abs(c - t) for c in cands)
    near = [c for c in cands if abs(c - t) == best]
    if len(near) == 1:
        return near[0]
    if mode == "half_even":
        return next(c for c in near if c % 2 == 0)
    return max(near, key=abs)


# Verifies: TST-006, NUM-027
@pytest.mark.parametrize("mode", fp.MODES)
def test_both_formulations_match_the_brute_force_definition(mode: str) -> None:
    for t in grid():
        want = brute(t, mode)
        assert fp.round_rational(t, mode) == want, (t, mode)
        assert fp.round_divmod(t.numerator, t.denominator, mode) == want, (t, mode)


# Verifies: TST-006, NUM-028
def test_place_saturates_and_wraps_by_definition() -> None:
    for name in ("S1.3", "U0.4", "S4.0", "U2.2"):
        fmt = fp.parse_format(name)
        modulus = 1 << fmt.width
        for v in range(fmt.lo - 2 * modulus, fmt.hi + 2 * modulus + 1):
            checked, sat, wrap = fp.place(fmt, v)
            assert (checked == str(v)) == (fmt.lo <= v <= fmt.hi)
            assert checked in (str(v), "none")
            assert sat == min(max(v, fmt.lo), fmt.hi)
            assert fmt.lo <= wrap <= fmt.hi
            assert (wrap - v) % modulus == 0


# Verifies: TST-006, NUM-029
@pytest.mark.parametrize("mode", fp.MODES)
def test_to_f64_returns_the_correct_neighbour(mode: str) -> None:
    # Values with 54 to 64 significant bits, including exact ties between binary64 neighbours.
    for shift in range(0, 11):
        for k in (1, 2, 3, 5):
            raw = (1 << (53 + shift)) + k
            for sign in (1, -1):
                x = Fraction(sign * raw, 1 << 30)
                y = fp.to_f64(x, mode)
                if Fraction(y) == x:
                    continue
                if Fraction(y) < x:
                    lo, hi = y, math.nextafter(y, math.inf)
                else:
                    lo, hi = math.nextafter(y, -math.inf), y
                assert Fraction(lo) < x < Fraction(hi)
                d_lo, d_hi = x - Fraction(lo), Fraction(hi) - x
                if mode == "floor":
                    want = lo
                elif mode == "trunc":
                    want = lo if x > 0 else hi
                elif d_lo != d_hi:
                    want = lo if d_lo < d_hi else hi
                elif mode == "half_even":
                    want = lo if fp.significand(lo) % 2 == 0 else hi
                else:
                    want = lo if abs(lo) > abs(hi) else hi
                assert y == want, (x, mode)


# Verifies: TST-006
def test_bad_formats_and_modes_are_rejected() -> None:
    for bad in ("Q1.7", "S1", "S40.40", "U0.0", "X", "S0.8", "S0.1"):
        with pytest.raises(fp.FixedError):
            fp.parse_format(bad)
    with pytest.raises(fp.FixedError):
        fp.round_rational(Fraction(1, 2), "nearest")
    with pytest.raises(fp.FixedError):
        fp.round_divmod(1, 0, "floor")
    with pytest.raises(fp.FixedError):
        fp.f64_from_bits("f64:00")


# Verifies: TST-006
def test_f64_fields_round_trip() -> None:
    for x in (0.0, -0.0, math.inf, -math.inf, math.ulp(0.0), -math.pi):
        assert fp.f64_from_bits(fp.f64_bits(x)).hex() == x.hex()
    assert math.isnan(fp.f64_from_bits(fp.f64_bits(math.nan)))


# Verifies: TST-006, NUM-027, NUM-028, NUM-029
def test_table_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    params = golden.Params(table=golden.FIXED_TABLE)
    text = golden.generate(params)
    assert text == golden.generate(params)
    assert golden.data_rows(text) > 0
    header = [ln for ln in text.splitlines() if ln.startswith("#")]
    assert f"# table: {golden.FIXED_TABLE}" in header
    assert f"# command: {params.command()}" in header
    out = tmp_path / f"{golden.FIXED_TABLE}.csv"
    cmd = [sys.executable, "-m", "vectors_gen", "generate", golden.FIXED_TABLE, "--out", str(out)]
    subprocess.run(cmd, cwd=TOOLS, check=True)  # noqa: S603 (fixed argument list)
    assert out.read_text(encoding="utf-8") == text
    assert golden.check_table(out) == []


# Verifies: TST-006
def test_table_rejects_sampling_options() -> None:
    with pytest.raises(golden.GoldenError):
        golden.Params(table=golden.FIXED_TABLE, rows=1).validate()


# Verifies: TST-006, NUM-027
def test_every_row_satisfies_its_definition() -> None:
    """Re-derive every rounded row from the table's own inputs with the brute-force rounding."""
    lines = [
        ln
        for ln in golden.generate(golden.Params(table=golden.FIXED_TABLE)).splitlines()
        if ln and not ln.startswith("#")
    ][1:]
    seen_ops: set[str] = set()
    for line in lines:
        op, mode, fmt_name, out_name, a, b, checked, sat, wrap = line.split(",")
        seen_ops.add(op)
        fmt = fp.parse_format(fmt_name)
        if op == "mul":
            t = Fraction(int(a) * int(b), 1 << fmt.frac)
        elif op == "div":
            # Checked and saturating only; by zero: none and MAX/MIN/0 by the dividend's sign.
            assert wrap == "-", line
            if int(b) == 0:
                end = fmt.hi if int(a) > 0 else fmt.lo if int(a) < 0 else 0
                assert (checked, int(sat)) == ("none", end), line
                continue
            want = fp.place(fmt, brute(Fraction(int(a) << fmt.frac, int(b)), mode))
            assert (checked, int(sat)) == want[:2], line
            continue
        elif op == "requant":
            t = Fraction(int(a) << fp.parse_format(out_name).frac, 1 << fmt.frac)
            fmt = fp.parse_format(out_name)
        else:
            continue
        assert fp.place(fmt, brute(t, mode)) == (checked, int(sat), int(wrap)), line
    assert {
        "add",
        "sub",
        "neg",
        "mul",
        "div",
        "requant",
        "to_int",
        "to_f64",
        "from_f64",
    } <= seen_ops
