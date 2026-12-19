# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the ODE part of ``vectors_gen`` (ROADMAP 10.1; TST-006, ADR-0012).

The coefficient tables, the problems and their references and the calibration model are tested
on the pytest subset (closed-form problems; the candidate problems, whose ``odefun`` references
take minutes, run in ``vectors_gen ode-verify``). Independent checks: the rooted-tree counts and
densities against their known values; DOPRI5's exact order conditions and that it is not of order
6; the refined DOP853 table against its published decimals, the agreement of two precisions and
the order conditions at the check precision; perturbing a single coefficient must break them;
closed forms against ``odefun``; the model's fixed-step and dense orders; the NUM-033 properties
in the model (sensitivities excluded leave y and the steps unchanged; the steps follow from the
recorded f64 norms alone). No numeric literal is an expected value (TST-001).
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from mpmath import mp, mpf

from vectors_gen import golden, ode_cli
from vectors_gen import ode_model as om
from vectors_gen import ode_problems as op
from vectors_gen import ode_tableaus as ot

# Number of rooted trees with n vertices, n = 1..8 (OEIS A000081); strings, not code literals.
TREE_COUNTS = "1 1 2 4 9 20 48 115"
# Densities gamma of the trees of order <= 3: o, [o], [o, o], [[o]].
GAMMAS_TO_3 = "1 2 3 6"


@pytest.fixture(scope="module")
def dop853_report() -> ot.Dop853Report:
    return ot.dop853_report()


# Verifies: TST-006
def test_rooted_trees_match_known_counts_and_densities() -> None:
    counts = [int(c) for c in TREE_COUNTS.split()]
    trees = ot.rooted_trees(len(counts))
    assert [sum(1 for t in trees if t.order == n) for n in range(1, len(counts) + 1)] == counts
    assert sorted(t.gamma for t in trees if t.order <= 3) == [int(g) for g in GAMMAS_TO_3.split()]
    # gamma(tall tree of order n) = n!: the chain [[...[o]...]]
    chain: tuple[object, ...] = ()
    for n in range(2, len(counts) + 1):
        chain = (chain,)
        rt = next(t for t in trees if t.tree == chain)
        assert rt.gamma == math.factorial(n)


# Verifies: NUM-030, NUM-031
def test_dopri5_exact_order_conditions() -> None:
    rep = ot.dopri5_check()
    assert not any(rep.row_sums)
    assert not any(rep.main)
    assert not any(rep.embedded)
    assert not any(rep.dense)
    assert rep.main_order6_nonzero > 0  # exactly order 5, as a 5(4) pair
    # the embedded weights are not of order 5
    one = Fraction(1)
    bhat5 = ot.order_residuals(ot.DOPRI5_A, ot.DOPRI5_BHAT, 5, one)
    assert any(bhat5)
    # FSAL: the 7th stage is the 5th-order solution
    assert ot.DOPRI5_A[6] == ot.DOPRI5_B


# Verifies: NUM-030
def test_dopri5_perturbed_coefficient_fails() -> None:
    a = [dict(r) for r in ot.DOPRI5_A]
    a[4][2] += Fraction(1, 10**9)
    assert any(ot.order_residuals(a, ot.DOPRI5_B, 5, Fraction(1)))


# Verifies: NUM-030, NUM-031, TST-006
def test_dop853_refined_table_is_consistent(dop853_report: ot.Dop853Report) -> None:
    bound = mpf(ot.RESIDUAL_BOUND)
    assert set(dop853_report.max_residual) == {
        "row sums", "b order 8", "b-hat5 order 5", "b-hat3 order 3", "dense order 7",
    }  # fmt: skip
    for name, worst in dop853_report.max_residual.items():
        assert worst <= bound, name
    assert dop853_report.agree_digits_ok
    assert dop853_report.decimal_findings == []
    assert dop853_report.closed_findings == []
    assert dop853_report.dense_row_deviation <= mpf(ot.DENSE_ROW_AGREE)


# Verifies: NUM-030
def test_dop853_published_decimals_are_only_30_digit_consistent() -> None:
    # The unrefined decimals miss the order conditions by far more than the bound: refining is
    # needed for double-double (ADR-0012, Coefficients).
    with mp.workprec(ot.WORK_PREC):
        closed = ot.closed_values()
        vals = {
            k: ot._qs6(closed[k]) if k in closed else mpf(v) for k, v in ot.decimal_values().items()
        }
        raw = ot.Dop853(ot.WORK_PREC, vals, (0, 0), (0, 0))
        worst = max(max(abs(r) for r in rs) for rs in ot.dop853_residuals(raw).values())
    assert worst > mpf(ot.RESIDUAL_BOUND)
    assert worst < mpf(10) ** (-(ot.DECIMAL_DIGITS - 4))


# Verifies: NUM-030
def test_dop853_perturbed_refined_coefficient_fails() -> None:
    t = ot.dop853()
    with mp.workprec(ot.CHECK_PREC):
        vals = dict(t.values)
        key = ("A", 9, 6)
        vals[key] = vals[key] * (1 + mpf(10) ** -40)
        bad = ot.Dop853(ot.CHECK_PREC, vals, (0, 0), (0, 0))
        worst = max(abs(r) for r in ot.dop853_residuals(bad)["b order 8"])
    assert worst > mpf(ot.RESIDUAL_BOUND)


# Verifies: NUM-030
def test_dop853_bhat3_and_closed_nodes() -> None:
    assert ot.closed_form_findings() == []
    # c_2 = 2/3 c_3 = 4/9 c_4 (Prince & Dormand's choice): a check of the identified closed forms
    c = [ot.CLOSED_C[i] for i in (1, 2, 3)]
    assert (c[0][0] * 3, c[0][1] * 3) == (c[1][0] * 2, c[1][1] * 2)
    assert (c[1][0] * 3, c[1][1] * 3) == (c[2][0] * 2, c[2][1] * 2)


# Verifies: NUM-030
def test_double_word_rounding() -> None:
    third = Fraction(1, 3)
    hi, lo = ot.double_word(third)
    assert hi == float(third)
    rest = third - Fraction(hi)
    assert lo == float(rest)
    assert abs(Fraction(lo)) <= Fraction(math.ulp(hi)) / 2
    assert abs(third - Fraction(hi) - Fraction(lo)) <= Fraction(math.ulp(lo)) / 2


# Verifies: NUM-030, TST-006
def test_tableau_text_rows(dop853_report: ot.Dop853Report) -> None:
    text = ot.tableau_text(golden.source_sha256())
    rows = [ln.split(",") for ln in text.splitlines() if not ln.startswith("#")][1:]
    methods = {r[0] for r in rows}
    assert methods == {"DOPRI5", "DOP853"}
    for r in rows:
        hi, lo = float.fromhex(r[6]), float.fromhex(r[7])
        with mp.workprec(ot.CHECK_PREC):
            v = mpf(r[4])
            assert abs(v - mpf(hi) - mpf(lo)) <= abs(v) * mpf(2) ** -104 or v == 0
        if r[5]:
            num, _, den = r[5].partition("/")
            exact = Fraction(int(num), int(den or 1))
            assert hi == float(exact)
            assert lo == float(exact - Fraction(hi))
    assert f"generator_source_sha256: {golden.source_sha256()}" in text


# Verifies: NUM-030, TST-006
def test_closed_forms_against_odefun() -> None:
    assert ode_cli.crosscheck_findings(small=True, verbose=False) == []


# Verifies: NUM-031
def test_crossing_times_are_roots() -> None:
    bound = mpf(ode_cli.CROSSCHECK_BOUND)
    for p in op.PROBLEMS:
        if p.events:
            assert op.crossing_check(p) <= bound, p.pid
            for ev in p.events:
                assert ev.crossings(), ev.name


# Verifies: TST-006
def test_inputs_are_binary64() -> None:
    for p in op.PROBLEMS:
        for v in (p.t0, p.t_end, *p.y0):
            assert Fraction(float(v)) == v, p.pid
    assert Fraction(float(op.LRNZ_BETA)) == op.LRNZ_BETA


# Verifies: TST-006
def test_references_agree_at_two_precisions() -> None:
    for p in op.PROBLEMS:
        if not p.candidate:
            ref = op.reference(p, p.t_end)
            assert len(ref) == p.dim
    text = op.references_text([op.BY_ID["HO"], op.BY_ID["LOGI"]], golden.source_sha256())
    assert "HO,0,phi," in text
    assert "event:LOGI-Y34:+1" in text


# Verifies: TST-006
def test_reference_disagreement_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    p = op.BY_ID["SQR"]
    real = op.solution

    def skewed(prob: op.Problem, t: Fraction, prec: int) -> list[object]:
        out = real(prob, t, prec)
        if prec == op.REF_CHECK_PREC:
            with mp.workprec(prec):
                out = [v * (1 + mpf(10) ** -40) for v in out]
        return out

    monkeypatch.setattr(op, "solution", skewed)
    with pytest.raises(op.OdeReferenceError):
        op.reference(p, p.t_end)


# Verifies: NUM-030, NUM-031
def test_model_orders() -> None:
    assert ode_cli.order_findings(verbose=False) == []


# Verifies: NUM-030
def test_model_small_runs_reach_t_end() -> None:
    assert ode_cli.model_findings(small=True, verbose=False) == []


# Verifies: NUM-030
def test_model_invariance_and_controller() -> None:
    assert ode_cli.invariance_findings() == []


# Verifies: NUM-030
def test_model_behaviour() -> None:
    p = op.BY_ID["HO"]
    tol = float("1e-6")
    bad = om.integrate(p, om.Options(om.Method.DOPRI5, -tol, tol), "F64")
    assert bad.termination is om.Termination.INVALID_INPUT
    nan = om.integrate(p, om.Options(om.Method.DOPRI5, math.nan, tol), "F64")
    assert nan.termination is om.Termination.INVALID_INPUT
    budget = om.integrate(p, om.Options(om.Method.DOP853, tol, tol, max_steps=3), "F64")
    assert budget.termination is om.Termination.STEP_BUDGET
    assert budget.steps_accepted == 3
    ok = om.integrate(p, om.Options(om.Method.DOP853, tol, tol), "F64")
    assert ok.termination is om.Termination.REACHED
    assert ok.t == op._m(p.t_end)
    per_step = om.EVALS_PER_STEP[om.Method.DOP853]
    attempts = ok.steps_accepted + ok.steps_rejected
    assert ok.rhs_evaluations == 2 + per_step * attempts  # f(t0) and the starting-step Euler f


# Verifies: NUM-030
def test_model_backward_integration() -> None:
    p = op.BY_ID["LOGI"]
    back = op.Problem(
        "LOGI-BACK", "LOGI from t_end to t0", "closed form", False, p.t_end, p.t0,
        tuple(Fraction(float(v)) for v in [_logi_at(p.t_end)]), p.rhs, p.exact,
    )  # fmt: skip
    tol = float("1e-8")
    run = om.integrate(back, om.Options(om.Method.DOP853, tol, tol), "F64")
    assert run.termination is om.Termination.REACHED
    assert run.t == op._m(p.t0)
    assert all(h < 0 for h in run.hs)


def _logi_at(t: Fraction) -> float:
    with mp.workprec(op.REF_PREC):
        return float(op._logi_exact(op._m(t))[0])


# Verifies: NUM-031
def test_model_locates_events() -> None:
    p = op.BY_ID["HO"]
    tol = float("1e-10")
    run = om.integrate(p, om.Options(om.Method.DOP853, tol, tol), "F64")
    want = p.events[0].crossings()
    assert [d for _, _, d in run.events] == [d for _, d in want]
    with mp.workprec(op.REF_PREC):
        worst = max(abs(t - w) for (_, t, _), (w, _) in zip(run.events, want, strict=True))
    assert worst < mpf(tol) * 100


# Verifies: NUM-030
def test_proportionality_slope_of_a_power_law() -> None:
    tols = [10.0**-k for k in range(4, 9)]
    errs = [t ** (7 / 8) for t in tols]
    assert math.isclose(om.proportionality_slope(errs, tols), 7 / 8)
