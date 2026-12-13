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


def check_f64_rounding(y: float, x: Fraction, mode: str) -> None:
    """Assert that binary64 ``y`` is ``x`` or the neighbour of ``x`` that ``mode`` selects."""
    if Fraction(y) == x:
        return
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


# Verifies: TST-006, NUM-029
@pytest.mark.parametrize("mode", fp.MODES)
def test_to_f64_returns_the_correct_neighbour(mode: str) -> None:
    # Values with 54 to 64 significant bits, including exact ties between binary64 neighbours.
    for shift in range(0, 11):
        for k in (1, 2, 3, 5):
            raw = (1 << (53 + shift)) + k
            for sign in (1, -1):
                x = Fraction(sign * raw, 1 << 30)
                check_f64_rounding(fp.to_f64(x, mode), x, mode)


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


def _three(want: tuple[str, int, int]) -> tuple[str, str, str]:
    return want[0], str(want[1]), str(want[2])


def rounded_result(fields: list[str]) -> tuple[fp.Fmt, int]:
    """Return the target format and ``R`` of the exact result of an add, sub, neg, mul or
    requant row (for add, sub and neg the exact result is an integer, which ``R`` keeps)."""
    op, mode, fmt_name, out_name, a, b = fields[:6]
    fmt = fp.parse_format(fmt_name)
    x, y = int(a), (0 if b == "-" else int(b))
    if op == "requant":
        out = fp.parse_format(out_name)
        return out, brute(Fraction(x << out.frac, 1 << fmt.frac), mode)
    exact = {
        "add": Fraction(x + y),
        "sub": Fraction(x - y),
        "neg": Fraction(-x),
        "mul": Fraction(x * y, 1 << fmt.frac),
    }[op]
    return fmt, brute(exact, mode)


def expected_div_row(mode: str, fmt: fp.Fmt, a: int, b: int) -> tuple[str, str, str]:
    """Checked and saturating only; by zero: none and MAX/MIN/0 by the dividend's sign."""
    if b == 0:
        return "none", str(fmt.hi if a > 0 else fmt.lo if a < 0 else 0), "-"
    c, s_, _ = fp.place(fmt, brute(Fraction(a << fmt.frac, b), mode))
    return c, str(s_), "-"


def expected_from_f64_row(mode: str, fmt: fp.Fmt, x: float) -> tuple[str, str, str]:
    """Return the ``from_f64`` row of ``x``: the special values by their registered rule (NaN:
    none and 0; an infinity: none and the end of its sign), others by the brute-force rounding."""
    if math.isnan(x):
        return "none", "0", "-"
    if math.isinf(x):
        return "none", str(fmt.hi if x > 0 else fmt.lo), "-"
    c, s_, _ = fp.place(fmt, brute(Fraction(x) * (1 << fmt.frac), mode))
    return c, str(s_), "-"


# Verifies: TST-006, NUM-027, NUM-028, NUM-029
def test_every_row_satisfies_its_definition() -> None:
    """Re-derive every row of the table from its own inputs (no op is skipped)."""
    lines = [
        ln
        for ln in golden.generate(golden.Params(table=golden.FIXED_TABLE)).splitlines()
        if ln and not ln.startswith("#")
    ][1:]
    seen_ops: set[str] = set()
    for line in lines:
        fields = line.split(",")
        op, mode, fmt_name, _, a, b, checked, sat, wrap = fields
        seen_ops.add(op)
        fmt = fp.parse_format(fmt_name)
        got = (checked, sat, wrap)
        if op == "to_f64":
            assert (sat, wrap) == ("-", "-"), line
            check_f64_rounding(fp.f64_from_bits(checked), Fraction(int(a), 1 << fmt.frac), mode)
        elif op == "from_f64":
            assert got == expected_from_f64_row(mode, fmt, fp.f64_from_bits(a)), line
        elif op == "div":
            assert got == expected_div_row(mode, fmt, int(a), int(b)), line
        elif op == "to_int":
            assert got == (str(brute(Fraction(int(a), 1 << fmt.frac), mode)), "-", "-"), line
        else:
            target, v = rounded_result(fields)
            assert got == _three(fp.place(target, v)), line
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
