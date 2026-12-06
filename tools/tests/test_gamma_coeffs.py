# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the ln Gamma coefficient generator ``gamma_coeffs`` (ADR-0008, TST-006, NUM-011)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from mpmath import mp

import gamma_coeffs

ROOT = Path(__file__).resolve().parents[2]
COMMITTED = ROOT / gamma_coeffs.OUT_REL


# Verifies: NUM-011, TST-006
def test_committed_table_is_current() -> None:
    """Regenerating the table reproduces the committed Rust file byte for byte."""
    assert COMMITTED.read_bytes() == gamma_coeffs.generate().encode("utf-8")
    assert gamma_coeffs.main(["--check", str(COMMITTED)]) == 0


# Verifies: TST-006
def test_check_mode_reports_a_stale_file(tmp_path: Path) -> None:
    stale = tmp_path / "gamma_coeffs.rs"
    stale.write_bytes(COMMITTED.read_bytes().replace(b"0.322_467", b"0.322_468"))
    assert gamma_coeffs.main(["--check", str(stale)]) == 1


# Verifies: TST-006
def test_header_records_provenance() -> None:
    text = COMMITTED.read_text(encoding="utf-8")
    assert f"mpmath {gamma_coeffs.PINNED_MPMATH} (BSD-3-Clause)" in text
    assert f"working precision: {gamma_coeffs.PREC} bits" in text
    assert f"check precision: {gamma_coeffs.CHECK_PREC} bits" in text
    assert f"command: `{gamma_coeffs.COMMAND}`" in text
    assert f"generator_sha256: {gamma_coeffs.script_sha256()}" in text


# Verifies: NUM-011
def test_double_words_are_exact_roundings() -> None:
    """hi is the nearest binary64 and lo the nearest binary64 of the remainder."""
    table = gamma_coeffs.table()
    with mp.workprec(gamma_coeffs.PREC):
        vals = gamma_coeffs.values()
    for name, words in table.items():
        for (hi, lo), v in zip(words, vals[name], strict=True):
            exact = gamma_coeffs.to_fraction(v)
            assert float(exact) == hi
            assert float(exact - Fraction(hi)) == lo
            assert abs(lo) <= abs(hi) * 2.0**-53


# Verifies: NUM-011
def test_coefficients_against_closed_forms() -> None:
    """zeta(2) - 1 = pi^2/6 - 1 (DLMF 25.6.1), B_2 = 1/6 (DLMF 24.2.1), the term counts."""
    table = gamma_coeffs.table()
    assert len(table["ZETA_SERIES"]) == 52
    assert len(table["STIRLING"]) == 15
    with mp.workprec(gamma_coeffs.PREC):
        zeta2 = gamma_coeffs.double_word((mp.pi**2 / 6 - 1) / 2)
        b2 = gamma_coeffs.double_word(mp.mpf(1) / 12)
    assert table["ZETA_SERIES"][0] == zeta2
    assert table["STIRLING"][0] == b2
    assert table["ZETA_SERIES"][1][0] < 0  # (-1)^3 (zeta(3) - 1)/3


# Verifies: NUM-011
def test_truncation_targets() -> None:
    with mp.workprec(gamma_coeffs.PREC):
        zeta_tail, stirling_next = gamma_coeffs.tails()
    assert zeta_tail < gamma_coeffs.ZETA_TAIL_LOG2_MAX
    assert stirling_next < gamma_coeffs.STIRLING_TAIL_LOG2_MAX


# Verifies: NUM-011
def test_rust_float_literals() -> None:
    """Every literal round-trips to its binary64 value; digits are grouped by three."""
    for words in gamma_coeffs.table().values():
        for pair in words:
            for x in pair:
                lit = gamma_coeffs.rust_float(x)
                assert float(lit.replace("_", "")) == x
                mant = lit.lstrip("-").split("e")[0]
                assert all(0 < len(g) <= 3 for g in mant.replace(".", "_").split("_"))
    assert gamma_coeffs.rust_float(float("-36108.77125372499")) == "-36_108.771_253_724_99"
    assert gamma_coeffs.rust_float(0.0) == "0.0"
    assert gamma_coeffs.rust_float(-0.0) == "-0.0"
