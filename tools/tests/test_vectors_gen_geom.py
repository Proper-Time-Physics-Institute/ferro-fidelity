# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the geometry error model of ``vectors_gen`` (ROADMAP 14.1; TST-006, ADR-0020).

Independent checks: the backend constants equal the registered rows (read from the vector files,
converted from ulp as ADR-0020 states); every closed-form bound pinned to its separately written
leading term; every bound against the binary64 model and the perturbed model (every operation at its
full registered bound, five sign patterns) on the registered families, with the family sizes and the
measured operations asserted; the conventions checked exactly; Dot2 against exact rationals and its
range rule; the thresholds; the source entry checks. Planted errors in the algorithms and in the
bounds are caught. No numeric literal is an expected value (TST-001).
"""

from __future__ import annotations

import argparse
import tomllib
from fractions import Fraction
from pathlib import Path

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import geom_cli
from vectors_gen import geom_model as gm

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"


def _row_value(row_id: str) -> tuple[str, Fraction]:
    """(unit, tolerance) of a registered row: the bound the model's constant comes from."""
    fname, _ = gm.PARAM_SOURCES[row_id]
    data = tomllib.loads((VECTORS / fname).read_text())
    for row in data["vector"]:
        if row["id"] == row_id:
            return row["unit"], Fraction(str(row["tolerance"]["abs"]))
    raise AssertionError(f"row {row_id} not found in {fname}")


# Verifies: TST-006, NUM-050, NUM-051
def test_params_equal_the_registered_rows() -> None:
    with mp.workprec(gm.REF_BITS):
        f64, dd = gm.PARAMS["F64"], gm.PARAMS["DD"]
        u, u2 = mpf(2) ** -53, mpf(2) ** -106
        # F64: k ulp of a result in [-1, 1] (sin, cos) is <= 2k u; of a relative quantity 2k u;
        # of atan2 (|y| <= pi, ulp(pi) = 4u) <= 4k u; the four operations and sqrt 0.5 ulp -> u.
        conv = {
            "REAL-F64-ADD-ULP": ("eps", 2),
            "REAL-F64-SUB-ULP": ("eps", 2),
            "REAL-F64-MUL-ULP": ("eps", 2),
            "REAL-F64-DIV-ULP": ("eps_div", 2),
            "REAL-F64-SQRT-ULP": ("r", 2),
            "REAL-F64-HYPOT-ULP": ("h", 2),
            "REAL-F64-SIN-ULP": ("s", 2),
            "REAL-F64-COS-ULP": ("s", 2),
            "REAL-F64-ATAN2-ULP": ("a", 4),
        }
        for rid, (field, per_ulp) in conv.items():
            unit, tol = _row_value(rid)
            assert unit.startswith("ulp"), rid
            assert getattr(f64, field) >= per_ulp * mpf(tol.numerator) / tol.denominator * u, rid
            assert getattr(f64, field) == per_ulp * mpf(tol.numerator) / tol.denominator * u, rid
        dd_map = {
            "REAL-DD-ADD-REL-ERR": "eps",
            "REAL-DD-SUB-REL-ERR": "eps",
            "REAL-DD-MUL-REL-ERR": "eps",
            "REAL-DD-DIV-REL-ERR": "eps_div",
            "REAL-DD-SQRT-REL-ERR": "r",
            "REAL-DD-HYPOT-REL-ERR": "h",
            "REAL-DD-SIN-ABS-ERR": "s",
            "REAL-DD-COS-ABS-ERR": "s",
            "REAL-DD-ATAN2-ABS-ERR": "a",
        }
        largest: dict[str, mpf] = {}
        for rid, field in dd_map.items():
            unit, tol = _row_value(rid)
            assert unit.startswith("u^2"), rid
            v = mpf(tol.numerator) / tol.denominator * u2
            largest[field] = max(largest.get(field, mpf(0)), v)
        for field, v in largest.items():
            assert getattr(dd, field) == v, field
        assert set(f64.rows) | set(dd.rows) <= set(gm.PARAM_SOURCES)


# Verifies: TST-006, NUM-050, NUM-051
@pytest.mark.parametrize("backend", sorted(gm.PARAMS))
def test_closed_forms_pinned_to_their_leading_terms(backend: str) -> None:
    assert gm.first_order_findings(gm.PARAMS[backend]) == []


# Verifies: TST-006, NUM-050, NUM-051
def test_a_changed_closed_form_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    p = gm.PARAMS["F64"]
    monkeypatch.setattr(gm, "bound_then", lambda q: gm.chord(2 * gm.gamma(3, q.eps)) + gm.m_norm(q))
    assert gm.first_order_findings(p)
    monkeypatch.undo()
    # delta_max without one division's rounding: the perturbed model attains the full value
    monkeypatch.setattr(gm, "delta_max", lambda q: 4 * q.h + q.eps_div)
    rep = gm.model_findings(small=True)
    assert any("delta_max" in f for f in rep.found)


# Verifies: TST-006, NUM-050, NUM-051
def test_thresholds() -> None:
    with mp.workprec(gm.REF_BITS):
        for bk, p in gm.PARAMS.items():
            th = gm.thresholds(p)
            assert th.tau_o == gm.TAU_O_EPS * p.eps
            assert th.tau_b == gm.TAU_B_EPS * p.eps
            assert th.tau_e == th.tau_t == mpf(2) ** -gm.TAU_E_EXP[bk]
            # tau_E is a power of two within a factor 2 of sqrt(eps)
            assert mpmath.sqrt(p.eps) / 2 <= th.tau_e <= 2 * mpmath.sqrt(p.eps)
            # tau_B exceeds the dot-product excess, so the main branch has cos(phi / 2) > 0
            assert th.tau_b > gm.between_errors(p)[0]
            # tau_O is above the E1 residue of a stored rotation's to_matrix (checked in the model)
            assert th.tau_o > 4 * gm.bound_to_matrix(p)[0]


# Verifies: TST-006, NUM-050, NUM-051
def test_conventions() -> None:
    assert gm.convention_findings() == []
    assert len(gm.SEQUENCES) == len(set(gm.SEQUENCES)) == 2 * 6
    assert sum(gm.seq_parts(s)[4] for s in gm.SEQUENCES) == 6


# Verifies: TST-006, NUM-051
def test_planted_convention_errors_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    good = gm.to_euler

    def wrong_gimbal(ar, q, seq, tau_e):  # type: ignore[no-untyped-def]
        a, b, g, deg = good(ar, q, seq, tau_e)
        return (-a, b, g, deg) if deg else (a, b, g, deg)

    monkeypatch.setattr(gm, "to_euler", wrong_gimbal)
    assert any("gimbal" in f for f in gm.convention_findings())
    monkeypatch.undo()
    real_hamilton = gm.hamilton
    monkeypatch.setattr(gm, "then", lambda ar, a, b: gm.renormalize(ar, real_hamilton(ar, a, b)))
    assert any("then" in f for f in gm.convention_findings())


# Verifies: TST-006, NUM-050
def test_dot2_and_range_rule() -> None:
    found, worst = gm.dot2_findings(gm.DOT2_SAMPLES[1])
    assert found == []
    assert 0 < worst["dot2_worst_ratio"] <= 1
    big = (2.0**600, 0.0, 0.0)
    with pytest.raises(gm.GeomError) as exc:
        gm.cross2(big, (0.0, 2.0**600, 0.0))
    assert exc.value.kind == "OutOfRange"


# Verifies: TST-006, NUM-050
def test_planted_dot2_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gm, "SPLIT_FACTOR", float(2**26 + 1))
    found, _ = gm.dot2_findings(gm.DOT2_SAMPLES[1])
    assert found


@pytest.fixture(scope="module")
def small_report() -> gm.Report:
    return gm.model_findings(small=True)


# Verifies: TST-006, NUM-050, NUM-051
def test_every_bound_holds_on_both_models(small_report: gm.Report) -> None:
    assert small_report.found == []
    assert small_report.cases == {
        f"{bk}:{op}": sizes[1]
        for bk, op in gm.all_combinations()
        for sizes in [gm.FAMILY_SIZES[op]]
    }
    for bk in gm.PARAMS:
        measured = {op for (b, _, op) in small_report.worst if b == bk}
        assert measured == gm.expected_operations(), bk
        models = {m for (b, m, _) in small_report.worst if b == bk}
        expected_models = {name for name, _ in gm.sign_patterns("x")} | (
            {"binary64"} if bk == "F64" else set()
        )
        assert models == expected_models, bk


# Verifies: TST-006, NUM-050, NUM-051
def test_the_adversary_attains_the_tight_bounds(small_report: gm.Report) -> None:
    # bounds with no slack in their proof: the perturbed model must reach most of them
    tight = ("cross_component", "dot", "norm_sq", "norm", "delta_max")
    for bk in gm.PARAMS:
        for op in tight:
            best = max(v for (b, _, o), v in small_report.worst.items() if b == bk and o == op)
            assert best > 1 - 1 / 8, (bk, op, best)


# Verifies: TST-006, NUM-050, NUM-051
def test_planted_algorithm_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # the stored quaternion left unnormalised after then: the delta_max row catches it
    real = gm.renormalize

    def sloppy(ar, q):  # type: ignore[no-untyped-def]
        r = real(ar, q)
        return tuple(c * (1 + 64 * gm.PARAMS["F64"].eps) for c in r)

    monkeypatch.setattr(gm, "renormalize", sloppy)
    rep = gm.model_findings(small=True)
    assert any("delta_max" in f for f in rep.found)


# Verifies: TST-006, NUM-050, NUM-051
def test_planted_bound_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # a dot bound without its third rounding (gamma_2) is exceeded by the perturbed model
    monkeypatch.setattr(gm, "bound_dot", lambda p: gm.gamma(2, p.eps))
    rep = gm.model_findings(small=True)
    assert any(" dot: " in f for f in rep.found)


# Verifies: TST-006, NUM-050, NUM-051
def test_source_checks() -> None:
    assert len(gm.SOURCE_CHECKS) == 9
    assert all(c.outcome and c.status for c in gm.SOURCE_CHECKS)
    names = " ".join(c.source for c in gm.SOURCE_CHECKS)
    for cited in (
        "Ogita",
        "Dekker",
        "Higham 2002",
        "Higham 1986",
        "Shepperd",
        "Shuster 1993",
        "Shoemake",
        "Black",
        "Markley",
    ):
        assert cited in names


# Verifies: TST-006
def test_cli_modes_run(capsys: pytest.CaptureFixture[str]) -> None:
    for cmd in ("geom-bounds", "geom-conventions", "geom-sources"):
        assert geom_cli.run(argparse.Namespace(cmd=cmd, small=True), "0" * 64) == []
    out = capsys.readouterr().out
    assert "GEOM-BOUNDS F64" in out
    assert "GEOM-BOUNDS DD" in out
