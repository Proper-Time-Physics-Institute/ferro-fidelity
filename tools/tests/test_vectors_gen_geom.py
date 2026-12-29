# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the geometry error model of ``vectors_gen`` (ROADMAP 14.1; TST-006, ADR-0020).

Independent checks: the backend constants equal the registered rows (read from the vector files,
converted from ulp as ADR-0020 states); every closed-form bound pinned to its separately written
leading term; every bound against the binary64 model and the perturbed model (every operation at its
full registered bound, five sign patterns) on the registered families, with the family sizes and the
measured operations asserted; the conventions checked exactly; Dot2 against exact rationals and its
range rule; the thresholds; the source entry checks. Planted errors in the algorithms and in the
bounds are caught (the full mutant run is ``tools/geom_mutants.py``). The bounds' expected values
come from the registered rows and the note: the headline constants, the thresholds and the family
sizes are written out here as the note states them (marked literals), so that a joint change of a
closed form and its leading term, or of a family size, fails (TST-001).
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
        # the registered values of the note's section 4, written out independently of the model:
        # F64 tau_O = 1024 u = 2^-43, tau_B = 64 u = 2^-47; DD from the largest of its add, sub and
        # mul rows (read from the vector file) times 2^10 and 2^6; tau_E = tau_T = 2^-26 and 2^-52
        dd_eps = (
            max(
                mpf(t.numerator) / t.denominator
                for t in (
                    _row_value(r)[1]
                    for r in ("REAL-DD-ADD-REL-ERR", "REAL-DD-SUB-REL-ERR", "REAL-DD-MUL-REL-ERR")
                )
            )
            * mpf(2) ** -106
        )
        want = {
            "F64": (mpf(2) ** -43, mpf(2) ** -47, mpf(2) ** -26),
            "DD": (dd_eps * 2**10, dd_eps * 2**6, mpf(2) ** -52),
        }
        for bk, p in gm.PARAMS.items():
            th = gm.thresholds(p)
            assert (th.tau_o, th.tau_b, th.tau_e) == want[bk], bk
            assert th.tau_t == th.tau_e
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
    assert set(small_report.cases) == {f"{bk}:{op}" for bk, op in gm.all_combinations()}
    # the pytest family sizes, written out (the note's registered families; not read from the model)
    small = {
        "vector": 12,
        "angle": 12,
        "then": 8,
        "apply": 8,
        "from_matrix": 8,
        "from_axis_angle": 8,
        "to_axis_angle": 8,
        "euler": 12,
        "between": 8,
        "triad": 6,
        "kinematics": 8,
        "between_threshold": 16,
        "e1_region": 8,
    }
    assert {op: sizes[1] for op, sizes in gm.FAMILY_SIZES.items()} == small
    for bk in gm.PARAMS:
        models = 5 + (1 if bk == "F64" else 0)  # five sign patterns, plus binary64 for F64
        assert models == len(gm.sign_patterns("x")) + (1 if bk == "F64" else 0)
        size = small
        # measurements actually made (not the family sizes): one per case and model, or a fixed
        # number per case; none may be skipped
        exact = {
            "dot": size["vector"],
            "angle": size["angle"],
            "then": size["then"],
            "apply": size["apply"],
            "to_matrix": 9 * size["apply"],
            "from_matrix": size["from_matrix"],
            "from_axis_angle": size["from_axis_angle"],
            "to_axis_angle": size["to_axis_angle"],
            "from_euler": len(gm.SEQUENCES) * size["euler"],
            "to_euler_beta": len(gm.SEQUENCES) * size["euler"],
            "triad": size["triad"],
            "rate": size["kinematics"],
            "angular_velocity": size["kinematics"],
            "eta_of_tau_o": size["e1_region"],
            "from_matrix_e1": size["e1_region"],
        }
        for op, n in exact.items():
            assert small_report.counts[bk, op] == n * models, (bk, op)
        # every Shepperd pivot met equally often (the from_matrix family cycles through them)
        for k in range(4):
            assert small_report.counts[bk, f"pivot{k}"] == size["from_matrix"] // 4 * models, (
                bk,
                k,
            )
        # both between branches and the outer Euler angles measured
        for op in ("between", "between_anti", "to_euler_outer"):
            assert small_report.counts[bk, op] >= 2 * models, (bk, op)
    for bk in gm.PARAMS:
        measured = {op for (b, _, op) in small_report.worst if b == bk}
        assert measured == gm.expected_operations(), bk
        model_names = {m for (b, m, _) in small_report.worst if b == bk}
        expected_models = {name for name, _ in gm.sign_patterns("x")} | (
            {"binary64"} if bk == "F64" else set()
        )
        assert model_names == expected_models, bk


# Verifies: TST-006, NUM-051
def test_antiparallel_bound_needs_c_d(small_report: gm.Report) -> None:
    # near the threshold the antiparallel errors stay within the bound built with c_d (the
    # branch-test excess) but exceed the same bound built with the to_matrix diagonal rounding,
    # the quantity the 14.1 draft also called c_d (refuting check, p4)
    for bk in gm.PARAMS:
        anti = max(
            v for (b, _, o), v in small_report.worst.items() if b == bk and o == "between_anti"
        )
        assert anti <= 1, bk
    assert small_report.extra["F64:anti_vs_rho_d"] > 1


# Verifies: TST-006, NUM-050, NUM-051
def test_behaviour() -> None:
    assert gm.behaviour_findings() == []


# Verifies: TST-006, NUM-051
def test_planted_behaviour_errors_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # orthogonal choosing the largest component: between(e_x, -e_x) fails
    real_norm = gm.normalize

    def largest(ar, a):  # type: ignore[no-untyped-def]
        u = real_norm(ar, a)
        mags = [abs(gm._mpf(c)) for c in u]
        k = mags.index(max(mags))
        e = tuple(ar.c(1 if i == k else 0) for i in range(3))
        return real_norm(ar, gm.cross(ar, u, e))

    monkeypatch.setattr(gm, "orthogonal", largest)
    assert any("between(e_" in f for f in gm.behaviour_findings())
    monkeypatch.undo()
    # Shepperd's tie rule changed to the last largest candidate
    real_pivot = gm.shepperd_pivot

    def last(ar, m):  # type: ignore[no-untyped-def]
        _, t = real_pivot(ar, m)
        tv = [gm._mpf(x) for x in t]
        return 3 - tv[::-1].index(max(tv)), t

    monkeypatch.setattr(gm, "shepperd_pivot", last)
    assert any("tie" in f for f in gm.behaviour_findings())
    monkeypatch.undo()
    # E1's NotOrthonormal check and TRIAD's Parallel check removed
    real_from = gm.from_matrix
    monkeypatch.setattr(gm, "from_matrix", lambda ar, m, tau_o: gm.shepperd(ar, m))
    assert any("non-orthonormal" in f for f in gm.behaviour_findings())
    monkeypatch.setattr(gm, "from_matrix", real_from)
    monkeypatch.setattr(gm, "norm", lambda ar, a: ar.c(1))
    assert any("TRIAD" in f for f in gm.behaviour_findings())


#: The headline constants of the note (sections 3 and 6), in units of each backend's eps, written
#: out to ten digits: delta_max, c_S (Shepperd at eta = 0), c_E (Euler beta and the outer
#: numerator, per class), c_d (between's branch-test excess), then, apply, from_axis_angle and
#: from_euler.
HEADLINE = {
    "F64": {
        "delta_max": "18.0",
        "c_S": "19.23205081",
        "c_E_beta_tb": "61.49713853",
        "c_E_beta_proper": "60.18499947",
        "c_E_outer_tb": "45.61797891",
        "c_E_outer_proper": "28.28427125",
        "c_d": "23.0",
        "then": "17.0",
        "apply": "51.14602679",
        "from_axis_angle": "21.16552506",
        "from_euler": "42.48528137",
    },
    "DD": {
        "delta_max": "10.32",
        "c_S": "15.97705081",
        "c_E_beta_tb": "58.07402902",
        "c_E_beta_proper": "57.52629567",
        "c_E_outer_tb": "28.44630029",
        "c_E_outer_proper": "17.42311109",
        "c_d": "15.32",
        "then": "13.16",
        "apply": "35.78602679",
        "from_axis_angle": "45.95286212",
        "from_euler": "134.9316016",
    },
}


# Verifies: TST-006, NUM-050, NUM-051
@pytest.mark.parametrize("backend", sorted(gm.PARAMS))
def test_headline_constants(backend: str) -> None:
    with mp.workprec(gm.REF_BITS):
        p = gm.PARAMS[backend]
        got = {
            "delta_max": gm.thresholds(p).delta_max,
            "c_S": gm.bound_from_matrix(p, mpf(0)),
            "c_E_beta_tb": gm.bound_to_euler_beta(p, proper=False),
            "c_E_beta_proper": gm.bound_to_euler_beta(p, proper=True),
            "c_E_outer_tb": gm.outer_numer(p, proper=False),
            "c_E_outer_proper": gm.outer_numer(p, proper=True),
            "c_d": gm.between_errors(p)[0],
            "then": gm.bound_then(p),
            "apply": gm.bound_apply(p),
            "from_axis_angle": gm.bound_from_axis_angle(p),
            "from_euler": gm.bound_from_euler(p),
        }
        assert set(got) == set(HEADLINE[backend])
        for k, v in HEADLINE[backend].items():
            assert abs(got[k] / p.eps / mpf(v) - 1) < mpf(10) ** -8, (backend, k)


# Verifies: TST-006, NUM-050, NUM-051
def test_closed_forms_at_a_coarse_precision() -> None:
    # at eps = 2^-8 the higher-order terms matter: each closed form recomputed here from its
    # statement in the note (Lemma A's D / (1 - D), the outer angles' D / (rho - D), Lemma C's
    # chord,
    # angular_velocity's |dq| / (1 - |dq|))
    with mp.workprec(gm.REF_BITS):
        c = mpf(2) ** -8
        p = gm.Params("F64", eps=c, eps_div=c, h=2 * c, s=c, a=2 * c, r=c, rows=())
        g2, g3, g4 = (n * c / (1 - n * c) for n in (2, 3, 4))
        nu = (1 + p.h) ** 2 - 1
        d = mpmath.sqrt((mpmath.sqrt(2) * g2 + nu * (1 + mpmath.sqrt(2) * g2)) ** 2 + g3**2)
        assert gm.bound_angle(p) == d / (1 - d) + p.a
        t = mpf(1) / 2
        assert abs(gm.chord(t) - 2 * mpmath.sin(mpmath.asin(t) / 2)) < mpf(2) ** -200
        dd, do = gm.bound_to_matrix(p)
        for proper, dnum in ((False, mpmath.sqrt(dd**2 + do**2)), (True, mpmath.sqrt(2) * do)):
            rho = mpf(1) / 4
            assert gm.bound_to_euler_outer(p, proper, rho) == dnum / (rho - dnum) + p.a
        dq = c
        assert gm.bound_angular_velocity(p, dq) == 2 * mpmath.sqrt(3) * g4 + 2 * dq / (1 - dq)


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
    # geom-verify --small runs geom-bounds, geom-conventions, geom-dot2, geom-model and geom-sources
    for cmd in ("geom-dot2", "geom-verify"):
        assert geom_cli.run(argparse.Namespace(cmd=cmd, small=True), "0" * 64) == []
    out = capsys.readouterr().out
    assert "GEOM-DOT2" in out
    assert "GEOM-MODEL F64 between_anti" in out
    assert "geom-verify: no finding" in out
    assert "GEOM-BOUNDS F64" in out
    assert "GEOM-BOUNDS DD" in out


# Verifies: TST-006
def test_cli_reports_an_unmeasured_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = gm.Report({}, [], {}, {}, {})
    monkeypatch.setattr(gm, "model_findings", lambda small: empty)
    _, found = geom_cli.model_lines(small=True)
    assert len(found) == len(gm.expected_operations())
    assert all("never measured" in f for f in found)
