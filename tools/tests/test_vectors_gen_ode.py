# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the ODE part of ``vectors_gen`` (ROADMAP 10.1, 10.2; TST-006, ADR-0012).

The coefficient tables, the problems and their references and the calibration model are tested
on the pytest subset (closed-form problems; the problems without a closed form, whose ``odefun``
references take minutes, run in ``vectors_gen ode-verify``). Independent checks: the rooted-tree
counts and densities against their known values; DOPRI5's exact order conditions and that it is
not of order 6; the refined DOP853 table against its published decimals, the agreement of two
precisions and the order conditions at the check precision; perturbing a single coefficient must
break them; closed forms against ``odefun``; the model's fixed-step and dense orders; the NUM-033
properties in the model (sensitivities excluded leave y and the steps unchanged; the steps follow
from the recorded f64 norms with the constants of the vector file, not the model's). The
controller factor (including a rejection clipped at facmin), the scaled RMS norm, the error
estimates, the starting step, the stage times (non-autonomous closed forms), the event directions
and the evaluation counts (counted calls) are pinned against values derived in the test from
ADR-0012 and HNW I, with every constant written out in the test. The vector file of ROADMAP 10.2
(``tests/vectors/ode.toml``): its controller constants equal the model's and the test's, its model
hash is current, and its constant, specification and closed-form reference rows regenerate; the
whole file regenerates in ``vectors_gen ode-verify`` (CI job ``ode generator``). No numeric
literal is an expected value (TST-001).
"""

from __future__ import annotations

import dataclasses
import math
import re
import tomllib
from fractions import Fraction
from typing import Any

import pytest
from mpmath import cos, mp, mpf, sqrt

from vectors_gen import golden, ode_cli, ode_fd_check
from vectors_gen import ode_model as om
from vectors_gen import ode_problems as op
from vectors_gen import ode_tableaus as ot
from vectors_gen import ode_vectors as ov

Num = om.Num
Vec = om.Vec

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
    assert Fraction(float(op.LORENZ_BETA)) == op.LORENZ_BETA


# Verifies: TST-006
def test_references_agree_at_two_precisions() -> None:
    for p in op.PROBLEMS:
        if not p.odefun_reference:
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


# ---------------------------------------------------------------------------------- numerics
# The tests below pin the model's numerics against values derived in the test from the formulas
# of ADR-0012 (Error control) and HNW I Sec. II.4, with every constant written out here, never
# read from ``ORDER``, ``DEFAULT_CONTROLLER``, ``EVALS_PER_STEP`` or the model's helpers.
#
# Controller constants as ADR-0012 and the model docstring record them (recalled from Hairer's
# codes; provenance in ROADMAP 10.2): (fac, facmin, facmax) and the exponent alpha per method.
HAND_CONTROLLER = {
    om.Method.DOPRI5: (Fraction(9, 10), Fraction(1, 5), Fraction(10), Fraction(1, 5)),
    om.Method.DOP853: (Fraction(9, 10), Fraction(333, 1000), Fraction(6), Fraction(1, 8)),
}
# The order exponent k of the starting step (ADR-0012: k = 5 for DOPRI5, 8 for DOP853).
HAND_START_ORDER = {om.Method.DOPRI5: 5, om.Method.DOP853: 8}
# Fixed-step global order (ADR-0012 Scope: DOPRI5 order 5, DOP853 order 8).
HAND_ORDER = {om.Method.DOPRI5: 5, om.Method.DOP853: 8}
# Right-hand-side evaluations per attempted step: DOPRI5 has 7 stages, the first reused from the
# previous step (FSAL), so 6 new ones; DOP853 has 12 stages plus the evaluation at the new point,
# which is the first stage of the next step, so 11 + 1 new ones (HNW I Sec. II.5, II.10).
HAND_EVALS = {om.Method.DOPRI5: 7 - 1, om.Method.DOP853: 12 - 1 + 1}
# Comparison slack: a few binary64 roundings, and a difference of rounded weights (the model's
# coefficients are rounded once to binary64, the test's are exact or at 256 bits).
REL_F64 = float(Fraction(1, 10**14))
REL_WEIGHTS = float(Fraction(1, 10**9))


def _hand_factor(method: om.Method, err: float, *, rejected: bool, after_reject: bool) -> float:
    """ADR-0012: h_new = h min(facmax, max(facmin, fac err^-alpha)); no growth after a rejection."""
    fac, facmin, facmax, alpha = (float(x) for x in HAND_CONTROLLER[method])
    if rejected:
        return float(max(facmin, fac * err ** (-alpha)))
    f = facmax if err == 0 else min(facmax, max(facmin, fac * err ** (-alpha)))
    return min(1.0, f) if after_reject else f


# Verifies: NUM-030
@pytest.mark.parametrize("method", list(om.Method))
def test_step_size_factor_is_the_adr_controller(method: om.Method) -> None:
    # HO from a small and from two large first steps: the first clips at facmax, the others are
    # rejected, the largest with an error so large that the factor clips at facmin (so a change
    # of facmin, such as DOP853's 0.333 to 0.3, fails); in between the factor is fac err^-alpha
    # unclipped. Budgeted so that no step is shortened to land on t_end.
    p = op.BY_ID["HO"]
    tol = float(Fraction(1, 10**6))
    _, facmin, facmax, _ = (float(x) for x in HAND_CONTROLLER[method])
    seen = set()
    for h0 in (float(Fraction(1, 2**12)), float(Fraction(5, 2)), float(Fraction(8))):
        run = om.integrate(p, om.Options(method, tol, tol, h0=h0, max_steps=8), "F64")
        assert run.termination is om.Termination.STEP_BUDGET
        after_reject = False
        for h, h_next, err in zip(run.attempted, run.attempted[1:], run.norms, strict=False):
            rejected = err > 1
            want = _hand_factor(method, err, rejected=rejected, after_reject=after_reject)
            assert math.isclose(h_next / h, want, rel_tol=REL_F64), (h0, err)
            if rejected:
                seen.add("reject-facmin" if want == facmin else "reject")
            elif want == facmax:
                seen.add("facmax")
            elif facmin < want < facmax and not after_reject:
                seen.add("interior")
            after_reject = rejected
    assert seen == {"reject", "reject-facmin", "facmax", "interior"}


# Verifies: NUM-030
def test_scaled_rms_norm_by_hand() -> None:
    # ADR-0012: err = sqrt((1/m) sum (e_i/sc_i)^2), sc_i = atol + rtol max(|y0_i|, |y1_i|).
    e, y0, y1 = [3, 4, 7], [1, -2, 5], [-3, 1, 0]
    atol, rtol = Fraction(1, 2), Fraction(1, 4)
    opts = om.Options(om.Method.DOPRI5, float(rtol), float(atol))
    for m in (len(e), 2):
        sc = [atol + rtol * max(abs(a), abs(b)) for a, b in zip(y0, y1, strict=True)]
        mean_sq = sum((Fraction(e[i]) / sc[i]) ** 2 for i in range(m)) / m
        want = math.sqrt(mean_sq)
        with mp.workprec(om.PREC["F64"]):
            got = om._norm([mpf(x) for x in e], [mpf(x) for x in y0], [mpf(x) for x in y1], m, opts)
        assert math.isclose(got, want, rel_tol=REL_F64)


def _poly_problem(power: int) -> op.Problem:
    """y' = t^power, y(0) = 0: the stages are k_i = (c_i h)^power from t = 0."""
    return op.Problem(
        "POLY", f"y' = t^{power}", "test", False, Fraction(0), Fraction(64), (Fraction(0),),
        lambda t, y: [t**power],
    )  # fmt: skip


# Verifies: NUM-030
@pytest.mark.parametrize("method", list(om.Method))
def test_error_estimate_by_hand(method: om.Method) -> None:
    # One step of size h from t = 0 on y' = t^q. The stages k_i = (c_i h)^q depend only on the
    # stage times, so the error estimate follows from the weights alone:
    #   DOPRI5: e = h sum (b_i - bhat_i) k_i, err = |e| / sc (ADR-0012, m = 1);
    #   DOP853: E5 = |sum e5_i k_i| / sc, E3 = |sum e3_i k_i| / sc (no h),
    #           err = |h| E5^2 / sqrt(E5^2 + E3^2 / 100);
    # with sc = atol + rtol max(|y0|, |y1|), y1 = h sum b_i k_i.
    q = 5
    h = Fraction(1, 2)
    atol, rtol = Fraction(1, 2**20), Fraction(1, 4)
    with mp.workprec(ot.WORK_PREC):
        if method is om.Method.DOPRI5:
            c = [mpf(x) for x in ot.DOPRI5_C]
            b = {j: mpf(v) for j, v in ot.DOPRI5_B.items()}
            bhat = {j: mpf(v) for j, v in ot.DOPRI5_BHAT.items()}
        else:
            t = ot.dop853()
            c, b = t.c()[:13], t.b()
            bhat5 = {j: b.get(j, mpf(0)) - v for j, v in t.e5().items()}
            bhat3 = t.bhat3()
        k = [(ci * mpf(h)) ** q for ci in c]
        y1 = mpf(h) * sum(v * k[j] for j, v in b.items())
        sc = mpf(atol) + mpf(rtol) * abs(y1)

        def weighted(w: dict[int, Num]) -> Num:
            return sum(w.get(j, mpf(0)) * k[j] for j in range(len(k)))

        if method is om.Method.DOPRI5:
            want = abs(mpf(h) * (weighted(b) - weighted(bhat))) / sc
        else:
            e5 = abs(weighted(b) - weighted(bhat5)) / sc
            e3 = abs(weighted(b) - weighted(bhat3)) / sc
            want = mpf(h) * e5**2 / sqrt(e5**2 + e3**2 / 100)
        assert want != 0
    run = om.integrate(
        _poly_problem(q), om.Options(method, float(rtol), float(atol), h0=float(h), max_steps=1),
        "F64",
    )  # fmt: skip
    assert run.attempted[0] == float(h)
    assert math.isclose(run.norms[0], float(want), rel_tol=REL_WEIGHTS)


# Verifies: NUM-030
@pytest.mark.parametrize("method", list(om.Method))
def test_starting_step_by_hand(method: om.Method) -> None:
    # HNW I Sec. II.4 as ADR-0012 states it, on y' = lam y, y0 = 1, all with sc = atol + rtol|y0|:
    #   d0 = |y0|/sc, d1 = |lam y0|/sc, h0 = d0/d1/100 (both >= 1e-5 here);
    #   y1 = y0 + h0 lam y0, d2 = |lam y1 - lam y0| / sc / h0 = lam^2 |y0| / sc;
    #   h1 = (1/100 / max(d1, d2))^(1/k), h = min(100 h0, h1).
    lam = Fraction(2)
    for tol in (Fraction(1, 2**10), Fraction(1, 10**6)):
        sc = tol + tol * 1
        d0, d1 = 1 / sc, lam / sc
        h0 = d0 / d1 / 100
        d2 = lam * lam / sc
        h1 = (Fraction(1, 100) / max(d1, d2)) ** (1 / HAND_START_ORDER[method])
        want = min(float(100 * h0), h1)
        assert want == h1  # the order exponent decides the step
        p = op.Problem(
            "EXP", "y' = 2 y", "test", False, Fraction(0), Fraction(64), (Fraction(1),),
            lambda t, y: [2 * y[0]],
        )  # fmt: skip
        run = om.integrate(p, om.Options(method, float(tol), float(tol), max_steps=1), "F64")
        assert math.isclose(run.attempted[0], want, rel_tol=REL_F64)


def _fixed_order(p: op.Problem, method: om.Method, steps: tuple[int, int]) -> float:
    errs = [
        om.global_error(p, om.integrate(p, om.Options(method, 0.0, 0.0, fixed_steps=n), "F64"))
        for n in steps
    ]
    return om.observed_order(errs, steps)[0]


# Verifies: NUM-030
@pytest.mark.parametrize("method", list(om.Method))
@pytest.mark.parametrize("pid", ["SQR", "ECOS"])
def test_non_autonomous_closed_forms(method: om.Method, pid: str) -> None:
    # SQR and ECOS have time-dependent right-hand sides, so the stage times t + c_i h matter: the
    # fixed-step global error against the closed form falls with the method's order, and a
    # tolerance-controlled run stays within a factor of the tolerance of the closed form.
    p = op.BY_ID[pid]
    steps = (64, 128) if method is om.Method.DOPRI5 else (16, 32)
    order = _fixed_order(p, method, steps)
    assert abs(order - HAND_ORDER[method]) < 1, order
    tol = float(Fraction(1, 10**8))
    run = om.integrate(p, om.Options(method, tol, tol), "F64")
    assert run.termination is om.Termination.REACHED
    assert om.global_error(p, run) < 100 * tol


def _g_slope_sign(p: op.Problem, ev: op.Event, tc: Num) -> int:
    """Sign of dg/dt along the closed-form solution at tc, by a central difference."""
    assert p.exact is not None
    with mp.workprec(op.REF_PREC):
        dt = mpf(2) ** -40
        gp = ev.g(tc + dt, p.exact(tc + dt))
        gm = ev.g(tc - dt, p.exact(tc - dt))
        return 1 if gp > gm else -1


# Verifies: NUM-031
def test_event_directions_are_the_sign_of_dg_dt() -> None:
    # A crossing is rising (+1) where g increases along the solution and falling (-1) where it
    # decreases; checked against the closed forms, independently of the recorded directions.
    for p in op.PROBLEMS:
        for ev in p.events:
            for tc, d in ev.crossings():
                assert d == _g_slope_sign(p, ev, tc), (ev.name, tc)
    # ECOS by hand: g = exp(sin t) - 2, dg/dt = exp(sin t) cos t, so the sign is that of cos t.
    ev = op.BY_ID["ECOS"].events[0]
    with mp.workprec(op.REF_PREC):
        for tc, d in ev.crossings():
            assert d == (1 if cos(tc) > 0 else -1)
    # The model's located ECOS crossings carry the sign of dg/dt too.
    p = op.BY_ID["ECOS"]
    tol = float(Fraction(1, 10**10))
    run = om.integrate(p, om.Options(om.Method.DOPRI5, tol, tol), "F64")
    assert len(run.events) == len(ev.crossings())
    for _, tc, d in run.events:
        assert d == _g_slope_sign(p, ev, tc)


# Verifies: NUM-030
@pytest.mark.parametrize("method", list(om.Method))
def test_rhs_evaluations_are_counted_calls(method: om.Method) -> None:
    # Wrap f with a counter: the reported count is the number of real calls, and that number is
    # 1 (f at t0) + 1 (the starting step's Euler point, when h0 is not given) + the new
    # evaluations per attempted step, with and without rejected steps.
    base = op.BY_ID["SQR"]
    calls = [0]

    def counted(t: Num, y: Vec) -> Vec:
        calls[0] += 1
        return base.rhs(t, y)

    p = dataclasses.replace(base, rhs=counted, events=())
    tol = float(Fraction(1, 10**8))
    for h0, start in ((None, 1), (float(base.t_end), 0)):
        calls[0] = 0
        run = om.integrate(p, om.Options(method, tol, tol, h0=h0), "F64")
        assert run.termination is om.Termination.REACHED
        attempts = run.steps_accepted + run.steps_rejected
        assert run.rhs_evaluations == calls[0]
        assert calls[0] == 1 + start + HAND_EVALS[method] * attempts
        if h0 is not None:
            assert run.steps_rejected > 0


# ---------------------------------------------------------------------------------- 10.2
@pytest.fixture(scope="module")
def ode_vectors() -> dict[str, dict[str, Any]]:
    data = tomllib.loads(ov.VECTOR_FILE.read_text(encoding="utf-8"))
    return {str(v["id"]): v for v in data["vector"]}


def _registered(rows: dict[str, dict[str, Any]], vid: str) -> Fraction:
    return Fraction(str(rows[vid]["value"]))


# Verifies: NUM-030, TST-002
@pytest.mark.parametrize("method", list(om.Method))
def test_registered_controller_constants_are_the_models_and_the_tests(
    method: om.Method, ode_vectors: dict[str, dict[str, Any]]
) -> None:
    # The vector file is the source of truth for the constants (provenance in its rows); the
    # model's DEFAULT_CONTROLLER and ORDER and this file's HAND_* tables must equal it.
    m = method.value
    fac, facmin, facmax, alpha = (
        _registered(ode_vectors, f"ODE-CTRL-{m}-{k}") for k in ("FAC", "FACMIN", "FACMAX", "ALPHA")
    )
    ctl = om.DEFAULT_CONTROLLER[method]
    assert (Fraction(ctl.fac), Fraction(ctl.facmin), Fraction(ctl.facmax)) == tuple(
        Fraction(float(x)) for x in (fac, facmin, facmax)
    )
    assert HAND_CONTROLLER[method] == (fac, facmin, facmax, alpha)
    assert Fraction(1, om.ORDER[method]) == alpha
    assert _registered(ode_vectors, f"ODE-CTRL-{m}-BETA") == 0
    assert _registered(ode_vectors, f"ODE-START-{m}-K") == HAND_START_ORDER[method]
    assert om.ORDER[method] == HAND_START_ORDER[method]
    assert ov.registered_controller()[method] == (
        float(fac),
        float(facmin),
        float(facmax),
        1.0 / float(1 / alpha),
    )


# Verifies: NUM-033
def test_controller_recompute_does_not_read_the_models_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The NUM-033 controller check takes its constants from the vector file: a model whose DOP853
    # exponent is 1/6 (the error of a draft of ADR-0012) is caught by it.
    assert ode_cli.invariance_findings() == []
    monkeypatch.setitem(om.ORDER, om.Method.DOP853, 6)
    found = ode_cli.invariance_findings()
    assert any("DOP853: step sizes" in f for f in found), found


# Verifies: TST-002, TST-006
def test_vector_file_records_the_current_model(ode_vectors: dict[str, dict[str, Any]]) -> None:
    sha = ov.model_sha256()
    calibrated = [v for v in ode_vectors.values() if "class: calibrated" in v["notes"]]
    assert calibrated
    for v in calibrated:
        assert f"sha256 of the three: {sha}" in v["source"], v["id"]


# Verifies: TST-002, NUM-032
def test_fd_rows_carry_the_rounding_floor(ode_vectors: dict[str, dict[str, Any]]) -> None:
    # Golden change of the -FD-ERR bands: MARGIN x the model plus 2 sqrt(N) EPSILON Y / delta,
    # rounded up to two digits, N and Y from the notes, EPSILON and delta from the backend.
    rows = [v for v in ode_vectors.values() if v["id"].endswith("-FD-ERR")]
    assert len(rows) == len(ov.BACKENDS) * len(om.Method) * len(ov.FD_PROBLEMS)
    for v in rows:
        backend = v["id"].split("-")[1]
        notes = re.fullmatch(r"class: calibrated\. Model: (\S+)\. Steps: (\d+)\. Y: (\S+)\.(.*)",
                             v["notes"])  # fmt: skip
        assert notes is not None, v["id"]
        model, steps, ymax = float(notes[1]), int(notes[2]), float(notes[3])
        delta = ov.FD_DELTA[backend]
        assert f"delta = 2^-{delta.denominator.bit_length() - 1} " in v["quantity"]
        floor = 2 * math.sqrt(steps) * 2.0 ** -om.EPS_BITS[backend] * ymax / float(delta)
        band = v["tolerance"]["abs"]
        # Notes print three digits; the band rounds up to two (at most a tenth more).
        assert floor + ov.MARGIN * model <= band * (1 + 1 / 100), v["id"]
        assert band <= (floor + ov.MARGIN * model) * (1 + 1 / 10), v["id"]
        assert v["tolerance_rationale"] == ov.fd_rationale(v["id"]), v["id"]
        # TST-003: the golden change of the band changed the rows' evidence too.
        assert v["retrieved"] == ov.FD_RETRIEVED, v["id"]
        assert v["verified_by"] == ov.FD_VERIFIED, v["id"]
    assert {v["id"] for v in rows} == set(ov.FD_CHECKED)


# Verifies: NUM-032
def test_fd_band_hand_values() -> None:
    # 2 sqrt(36) 2^-52 1 / 2^-26 = 12 / 2^26 = 1.788e-7, plus 4e-9: 1.828e-7, up to 1.9e-7.
    assert ov.fd_band("F64", 1e-9, 36, 1.0) == 1.9e-7  # lint: allow-literal(hand value of fd_band)
    # 2 sqrt(100) 2^-104 2 / 2^-52 = 40 / 2^52 = 8.88e-15 (the model's value 0), up to 8.9e-15.
    assert ov.fd_band("DD", 0.0, 100, 2.0) == 8.9e-15  # lint: allow-literal(hand value of fd_band)
    # 2 sqrt(4) 2^-52 0.5 / 2^-26 = 2^-25 = 2.98e-8, plus 4e-6: 4.03e-6, up to 4.1e-6.
    assert ov.fd_band("F64", 1e-6, 4, 0.5) == 4.1e-6  # lint: allow-literal(hand value of fd_band)


def _fd_job(backend: str, method: om.Method, pid: str) -> ov.Job:
    return ov.Job("fd", f"ODE-{backend}-{method.value}-{pid}", pid, backend, method,
                  ov.RUN_TOL[(backend, method)])  # fmt: skip


# Verifies: NUM-032
def test_fd_band_catches_a_flipped_jacobian() -> None:
    # The band with its rounding floor stays below the error of a wrong variational equation:
    # every Jacobian entry of LOGI (1 entry) and BRUSSEL (4 entries) with its sign flipped, f64,
    # both methods, exceeds the band, and the smallest factor is the one the row records.
    for method in om.Method:
        for pid in ov.FD_PROBLEMS:
            job = _fd_job("F64", method, pid)
            p = op.BY_ID[pid]
            good = ov.fd_measure(p, job)
            band = ov.fd_band("F64", good["fd"], good["steps"], good["ymax"])
            assert good["fd"] <= band
            ratios = {}
            for r in range(p.dim):
                for c in range(p.dim):
                    bad = ov.fd_measure(ode_fd_check.perturbed(p, (r, c), "flip"), job)
                    ratios[f"({r},{c})"] = bad["fd"] / band
                    assert ratios[f"({r},{c})"] > 1, (job.run_id, r, c)
            weakest = min(ratios, key=ratios.__getitem__)
            recorded, entry = ov.FD_CHECKED[f"{job.run_id}-FD-ERR"][3]["flip"]
            assert weakest == entry, job.run_id
            assert ratios[weakest] == pytest.approx(recorded, rel=1 / 100), job.run_id


# Verifies: NUM-032, TST-002
def test_fd_check_reproduces_the_recorded_f64_measurements() -> None:
    # vectors_gen ode-fd-check (the harness the -FD-ERR rationale cites) on the four f64 rows,
    # serially: the start-step spread and every wrong-Jacobian ratio the rows record.
    jobs = [j for j in ode_fd_check.fd_jobs() if j.backend == "F64"]
    assert len(jobs) == len(om.Method) * len(ov.FD_PROBLEMS)
    results = ode_fd_check.measure(jobs, 1)
    sp, det = ode_fd_check.spread(results), ode_fd_check.detection(results)
    assert ode_fd_check.findings(sp, det) == []
    for row, s in sp.items():
        over_model, over_band, cover, detect = ov.FD_CHECKED[row]
        assert s["max_over_model"] == pytest.approx(over_model, rel=1 / 100), row
        assert s["max_over_band"] == pytest.approx(over_band, rel=1 / 100), row
        assert s["floor_over_rise"] == pytest.approx(cover, rel=1 / 100), row
        for variant, (ratio, entry) in detect.items():
            got = {e: v[variant] for e, v in det[row].items()}
            assert min(got, key=got.__getitem__) == entry, (row, variant)
            assert got[entry] == pytest.approx(ratio, rel=1 / 100), (row, variant)


# Verifies: TST-002
def test_ulp_remainder_rows_state_one_tolerance(ode_vectors: dict[str, dict[str, Any]]) -> None:
    # Review of PR #75: the runs use rtol = atol = 1e-3 and the rows say so once, without the
    # default clause of the other behaviour rows.
    rows = [v for v in ode_vectors.values() if "-BEHAV-ULP-REMAINDER-" in v["id"]]
    assert len(rows) == len(ov.BACKENDS) * len(om.Method)
    for v in rows:
        setup = ov.BEHAVIOUR_TEXT[v["id"].split("-BEHAV-")[1].removesuffix("-MISMATCHES")][0]
        assert v["quantity"].startswith(setup), v["id"]
        assert v["quantity"].count("rtol = atol") == 1, v["id"]
        assert "unless stated" not in v["quantity"]


# Verifies: TST-002, TST-006
def test_vector_file_constant_spec_and_reference_rows_regenerate(
    ode_vectors: dict[str, dict[str, Any]],
) -> None:
    # The rows that need no model run regenerate exactly (the full file: vectors_gen ode-verify).
    closed = [p for p in op.PROBLEMS if not p.odefun_reference]
    model_noted = {"ODE-INVARIANT-SENSITIVITIES-MISMATCHES", "ODE-INVARIANT-CONTROLLER-MISMATCHES"}
    fresh = [
        *ov.constant_rows(),
        *(r for r in ov.spec_rows(None) if r["id"] not in model_noted),
        *ov.reference_rows(closed),
    ]
    for row in fresh:
        got = ode_vectors[row["id"]]
        want = tomllib.loads(ov.render([row]).split("schema_version = 1\n", 1)[1])["vector"][0]
        assert got == want, row["id"]
    ids = [str(r["id"]) for r in fresh]
    assert len(ids) == len(set(ids))


# Verifies: NUM-033, TST-002
def test_run_count_rows_recount_from_the_committed_rows(
    ode_vectors: dict[str, dict[str, Any]],
) -> None:
    # The -RUNS rows are counted from the committed rows, and each names its -MISMATCHES row.
    fresh = ov.run_count_rows(list(ode_vectors.values()))
    assert len(fresh) == 6
    for row in fresh:
        got = ode_vectors[row["id"]]
        want = tomllib.loads(ov.render([row]).split("schema_version = 1\n", 1)[1])["vector"][0]
        assert got == want, row["id"]
        assert str(row["id"]).removesuffix("-RUNS") + "-MISMATCHES" in ode_vectors
    runs = {str(r["id"]): int(r["value"]) for r in fresh}
    assert runs["ODE-INVARIANT-RESUME-RUNS"] == ov.RESUME_STEPS * (
        runs["ODE-INVARIANT-DENSE-RUNS"] + runs["ODE-INVARIANT-SENSITIVITIES-RUNS"]
    )
    assert runs["ODE-INVARIANT-CONTROLLER-RUNS"] == runs["ODE-INVARIANT-DENSE-RUNS"]
    # Dropping one accuracy row changes the counts it drives.
    fewer = [r for r in ode_vectors.values() if r["id"] != "ODE-F64-DOPRI5-HO-T08-ERR"]
    less = {str(r["id"]): int(r["value"]) for r in ov.run_count_rows(fewer)}
    assert less["ODE-INVARIANT-DENSE-RUNS"] == runs["ODE-INVARIANT-DENSE-RUNS"] - 1


# Verifies: NUM-030, NUM-032
def test_frozen_steps_replay_a_run_bit_for_bit() -> None:
    # The frozen-step mode of the forward-difference rows: replaying the accepted steps of a run
    # gives its y exactly.
    p = op.BY_ID["LOGI"]
    tol = float(Fraction(1, 10**8))
    for method in om.Method:
        run = om.integrate(p, om.Options(method, tol, tol), "F64")
        again = om.integrate(p, om.Options(method, tol, tol, step_sizes=tuple(run.hs)), "F64")
        assert again.y == run.y
        assert again.hs == run.hs


# Verifies: NUM-030
def test_infinite_rhs_is_non_finite_not_nan() -> None:
    # +-inf from f ends the run with NonFiniteValue even where the weights turn it into a NaN of
    # the new state; a NaN from f ends it with NanEncountered.
    for kind, want in (
        ("POSINF", om.Termination.NON_FINITE_VALUE),
        ("NEGINF", om.Termination.NON_FINITE_VALUE),
        ("NAN", om.Termination.NAN_ENCOUNTERED),
    ):
        p = ov._f_breaks(kind)
        for method in om.Method:
            tol = float(Fraction(1, 10**8))
            run = om.integrate(p, om.Options(method, tol, tol), "F64")
            assert run.termination is want, (kind, method)
            assert run.t <= mpf(1) / 2


# ---------------------------------------------------------------------------------- review #75
# StepSizeUnderflow (ADR-0012, row ODE-CTRL-UNDERFLOW-FACTOR): a step other than the last ends
# the run when h = 0 or |h| <= 16 EPSILON |t|; the last step (landing on t_end) is never tested.
HAND_UNDERFLOW_FACTOR = 16
HAND_EPS = {"F64": Fraction(1, 2**52), "DD": Fraction(1, 2**104)}


def _shifted_ho(t0: Fraction, t_end: Fraction) -> op.Problem:
    """HO without events on [t0, t_end] (y0 kept; only the termination is looked at)."""
    return dataclasses.replace(op.BY_ID["HO"], t0=t0, t_end=t_end, events=())


# Verifies: NUM-030, TST-002
def test_registered_underflow_factor_is_the_models_and_the_tests(
    ode_vectors: dict[str, dict[str, Any]],
) -> None:
    registered = _registered(ode_vectors, "ODE-CTRL-UNDERFLOW-FACTOR")
    assert registered == HAND_UNDERFLOW_FACTOR
    assert registered == om.UNDERFLOW_FACTOR


# Verifies: NUM-030
@pytest.mark.parametrize("backend", ["F64", "DD"])
@pytest.mark.parametrize("method", list(om.Method))
def test_underflow_threshold_by_hand(method: om.Method, backend: str) -> None:
    # From t = 1 with h0 = h_max = h: h = 16 EPSILON is at the threshold (StepSizeUnderflow before
    # any step, after the one evaluation f(t0)); h = 17 EPSILON is above it (the budget of two
    # steps ends the run). A landing step far below the threshold is taken: from t = 1 to
    # t_end = 1 + 8 EPSILON with h0 = 16 EPSILON the only step is shortened to 8 EPSILON.
    eps = HAND_EPS[backend]
    one = Fraction(1)
    tol = float(Fraction(1, 10**6))
    at = HAND_UNDERFLOW_FACTOR * eps
    above = (HAND_UNDERFLOW_FACTOR + 1) * eps
    p = _shifted_ho(one, 2 * one)
    run = om.integrate(p, om.Options(method, tol, tol, h0=float(at), h_max=float(at)), backend)
    assert run.termination is om.Termination.STEP_SIZE_UNDERFLOW
    assert run.steps_accepted == 0
    assert run.rhs_evaluations == 1
    budget = 2
    run = om.integrate(
        p, om.Options(method, tol, tol, h0=float(above), h_max=float(above), max_steps=budget),
        backend,
    )  # fmt: skip
    assert run.termination is om.Termination.STEP_BUDGET
    assert run.hs == [float(above)] * budget
    remainder = HAND_UNDERFLOW_FACTOR // 2 * eps
    land = _shifted_ho(one, one + remainder)
    run = om.integrate(land, om.Options(method, tol, tol, h0=float(at)), backend)
    assert run.termination is om.Termination.REACHED
    with mp.workprec(om.PREC[backend]):
        assert run.t == op._m(land.t_end)
    assert run.hs == [float(remainder)]


# Verifies: NUM-030
@pytest.mark.parametrize("method", list(om.Method))
def test_last_step_an_ulp_short_lands_on_t_end(method: om.Method) -> None:
    # The case of the review of PR #75 (rows ODE-*-BEHAV-ULP-REMAINDER-*): HO to t_end = 1 with
    # h0 = h_max = 0.1 in f64. Ten binary64 additions of 0.1 stop an ulp short of 1; the last step
    # is the remainder 1 - t (exact), far below 16 EPSILON |t|, and the run ends Reached at 1.
    h = float(Fraction(1, 10))
    t = 0.0
    while t + h < 1:
        t += h
    remainder = 1 - t
    assert 0 < remainder < float(HAND_UNDERFLOW_FACTOR * HAND_EPS["F64"])
    full = round(t / h)
    tol = float(Fraction(1, 10**3))
    p = _shifted_ho(Fraction(0), Fraction(1))
    run = om.integrate(p, om.Options(method, tol, tol, h0=h, h_max=h), "F64")
    assert run.termination is om.Termination.REACHED
    assert run.t == op._m(p.t_end)
    assert run.hs == [h] * full + [remainder]
    # The setup of the vector rows is this one.
    assert {"rtol": tol, "atol": tol, "h0": h, "h_max": h} == ov.ULP_REMAINDER_OPTS
    assert (ov.ULP_REMAINDER.t0, ov.ULP_REMAINDER.t_end) == (p.t0, p.t_end)


# Verifies: NUM-030
@pytest.mark.parametrize("method", list(om.Method))
def test_exact_landing_takes_no_extra_step(method: om.Method) -> None:
    # HO to t_end = 1 with h0 = h_max = 1/8: the eighth step reaches t_end exactly
    # (t + h - t_end = 0 counts as landing), so the run is eight steps of 1/8 and no more.
    h = Fraction(1, 8)
    t_end = Fraction(1)
    tol = float(Fraction(1, 10**3))
    p = _shifted_ho(Fraction(0), t_end)
    run = om.integrate(p, om.Options(method, tol, tol, h0=float(h), h_max=float(h)), "F64")
    assert run.termination is om.Termination.REACHED
    assert run.t == op._m(t_end)
    assert run.hs == [float(h)] * int(t_end / h)
    attempts = run.steps_accepted + run.steps_rejected
    assert run.rhs_evaluations == 1 + HAND_EVALS[method] * attempts


# Verifies: NUM-030
def test_error_norm_of_exactly_one_is_accepted() -> None:
    # ADR-0012: accept when err <= 1. One DOPRI5 step of h = 1/2 from t = 0 on y' = t^5 with
    # rtol = 0: err = |e| / atol. With atol = 1 the run reports |e|; with atol = |e| the norm is
    # exactly 1 and the step is accepted; with atol one ulp below |e| it is rejected.
    p = _poly_problem(5)
    h = float(Fraction(1, 2))
    one = float(Fraction(1))

    def first(atol: float) -> om.Run:
        return om.integrate(p, om.Options(om.Method.DOPRI5, 0.0, atol, h0=h, max_steps=1), "F64")

    e = first(one).norms[0]
    assert e > 0
    run = first(e)
    assert run.norms[0] == one
    assert run.steps_rejected == 0
    assert run.steps_accepted == 1
    assert run.hs == [h]
    run = first(math.nextafter(e, 0.0))
    assert run.norms[0] > one
    assert run.steps_rejected >= 1
    assert run.attempted[0] == h
    assert run.hs[0] < h


# Verifies: NUM-031
@pytest.mark.parametrize("direction", [1, -1, 0])
def test_event_direction_filter(direction: int) -> None:
    # A rising filter (+1) reports only crossings where g goes from < 0 to > 0, a falling one (-1)
    # only > 0 to < 0, and 0 both; HO's crossings of y0 = 0 alternate in direction on [0, 10].
    base = op.BY_ID["HO"]
    ev = dataclasses.replace(base.events[0], direction=direction)
    p = dataclasses.replace(base, events=(ev,))
    want = [d for _, d in ev.crossings() if direction in {0, d}]
    assert {d for _, d in ev.crossings()} == {1, -1}
    tol = float(Fraction(1, 10**10))
    for method in om.Method:
        run = om.integrate(p, om.Options(method, tol, tol), "F64")
        assert [d for _, _, d in run.events] == want, (method, direction)
