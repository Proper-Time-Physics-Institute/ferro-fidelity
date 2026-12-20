# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the dual-number part of ``vectors_gen`` (ROADMAP 11.1; TST-006, ADR-0013).

Independent checks of the generator: every closed-form partial derivative against ``mpmath.diff``
of the function itself; the exact derivatives at two precisions; the composition Jacobians against
``mpmath.diff``; the grids deterministic, seeded per operation and backend, inside their domains,
with exact cancellation of every multi-term rule where representable directions allow it. The
calibration model: every rule's correctly rounded error a few units of u (a wrong rule, planted by
monkeypatching, is caught at once); the worst case at the registered bounds never below it; those
bounds read from the vector files; a skipped term forms no coefficient. The conventions of
ADR-0013 D1 on the f64 model equal the values transcribed from the ADR, the three examples of
NUM-035's acceptance are read from ``docs/requirements/NUM.md`` itself, and the double-double
differences from the ADR are exactly the findings reported for ROADMAP 11.2. No numeric literal is
an expected value (TST-001).
"""

from __future__ import annotations

import math
import re
import tomllib
from pathlib import Path

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import dual_cli, golden
from vectors_gen import dual_compose as dcp
from vectors_gen import dual_conv as dc
from vectors_gen import dual_model as dm
from vectors_gen import dual_ops as do

REPO = Path(__file__).resolve().parents[2]
NUM_MD = REPO / "docs" / "requirements" / "NUM.md"
#: Operations of the small parametrised tests (every operation in dual-verify).
OPS = list(do.OPS)
#: The double-double convention cases whose rule differs from the ADR (ROADMAP 11.1 findings).
DD_DIFFERENT = "POWF-ZERO-BASE-DY-Y0 POWF-NEG-BASE"


# Verifies: TST-006, NUM-035
@pytest.mark.parametrize("name", OPS)
def test_partials_match_mpmath_diff(name: str) -> None:
    for backend in dm.BACKENDS:
        for case in do.grid(name, backend, dual_cli.DIFF_POINTS[1]):
            assert do.diff_crosscheck(case) <= do.DIFF_REL, (name, backend, case.index)


# Verifies: TST-006, NUM-035
@pytest.mark.parametrize("name", OPS)
def test_model_rules_round_correctly(name: str) -> None:
    forms = dm.POWF_FORMS if name == "powf" else ("literal",)
    for backend in dm.BACKENDS:
        for form in forms:
            m = do.measure(name, backend, do.SMALL_POINTS, form)
            assert m.components > 0
            label = f"{name}[{form}]" if name == "powf" else name
            if (label, backend) in dual_cli.CR_EXEMPT:
                continue
            assert m.cr <= dual_cli.CR_SANITY, (name, backend, form, m.cr, m.cr_at)
            assert m.worst >= m.cr
            assert m.agree <= do.AGREE_REL


# Verifies: TST-006
def test_grids_are_deterministic_and_seeded_per_operation() -> None:
    a = do.grid("atan2", "DD", do.SMALL_POINTS)
    assert a == do.grid("atan2", "DD", do.SMALL_POINTS)
    assert a != do.grid("atan2", "F64", do.SMALL_POINTS)
    assert do.seed_of("sin", "F64") != do.seed_of("cos", "F64")
    assert do.seed_of("sin", "F64") != do.seed_of("sin", "DD")


def _ulp(x: float) -> float:
    return math.ulp(x)


# Verifies: TST-006
def test_grids_stay_in_their_domains() -> None:
    for name in OPS:
        for backend in dm.BACKENDS:
            for case in do.grid(name, backend, do.SMALL_POINTS):
                for hi, lo in case.args + tuple(p for d in case.dirs for p in d):
                    assert math.isfinite(hi)
                    if backend == "F64":
                        assert lo == 0.0
                    else:
                        assert abs(lo) <= _ulp(hi) / 2
                v = [do.value(p) for p in case.args]
                if name in ("asin", "acos", "atanh"):
                    assert abs(v[0]) < 1
                if name in ("sqrt", "ln", "log2", "log10", "acosh"):
                    assert v[0] > 0
                if name == "acosh":
                    assert v[0] > 1
                if name == "rem_euclid":
                    assert v[1] > 0


# Verifies: TST-006, NUM-035
def test_exact_cancellation_directions() -> None:
    # The first cancellation component (after the unit and the random ones) cancels exactly for
    # every multi-term rule except powf, whose terms cannot cancel exactly with representable
    # directions (ROADMAP 11.1 finding).
    for name in do.MULTI_TERM:
        arity = dm.RULES[name].arity
        for backend in dm.BACKENDS:
            for case in do.grid(name, backend, do.SMALL_POINTS):
                comp = arity + 1
                exact, weight = do.exact_derivative(case, comp, do.PREC)
                assert weight > 0
                if name == "powf":
                    assert len(case.dirs) == comp + 1
                    continue
                # Exactly 0 up to the oracle's own rounding at PREC bits (the division's partials).
                assert abs(exact) <= do.AGREE_REL * weight, (name, backend, case.index)
                near, _ = do.exact_derivative(case, comp + 1, do.PREC)
                assert near != 0


# Verifies: TST-006
def test_exact_derivative_agrees_at_two_precisions() -> None:
    for name in ("powf", "atan2", "tan", "acosh"):
        for case in do.grid(name, "DD", do.SMALL_POINTS):
            for comp in range(len(case.dirs)):
                a, w = do.exact_derivative(case, comp, do.PREC)
                b, _ = do.exact_derivative(case, comp, do.CHECK_PREC)
                with mp.workprec(dm.WORK_PREC):
                    assert abs(a - b) <= do.AGREE_REL * max(abs(b), w)


def _swapped_mul(A: dm.Arith, v: dm.Values, _val: dm.Num, d: dm.Dirs, _p: dm.Num) -> dm.Num:
    return dm._sum(A, [None if dm.zero(d[0]) else A.mul(v[0], d[0]),
                       None if dm.zero(d[1]) else A.mul(v[1], d[1])])  # fmt: skip


_DIV = dm.RULES["div"].deriv


def _wrong_sign_div(A: dm.Arith, v: dm.Values, q: dm.Num, d: dm.Dirs, p: dm.Num) -> dm.Num:
    return -_DIV(A, v, q, d, p)


# Verifies: TST-006
@pytest.mark.parametrize(("name", "wrong"), [("mul", _swapped_mul), ("div", _wrong_sign_div)])
def test_a_wrong_rule_is_caught(
    name: str, wrong: dm.DerivFn, monkeypatch: pytest.MonkeyPatch
) -> None:
    rule = dm.RULES[name]
    monkeypatch.setitem(dm.RULES, name, dm.Rule(rule.arity, rule.value, wrong, "planted"))
    m = do.measure(name, "F64", do.SMALL_POINTS)
    assert m.cr > dual_cli.CR_SANITY


# Verifies: TST-006, NUM-035
def test_a_skipped_term_forms_no_coefficient() -> None:
    x = mpf(1) / 3
    for name in ("sin", "exp_m1", "asin", "tanh"):
        value_only = dm.ModelArith("DD", mode="count")
        dm.RULES[name].value(value_only, [x], None)
        skipped = dm.ModelArith("DD", mode="count")
        dm.apply(skipped, name, [x], [(mpf(0),)])
        used = dm.ModelArith("DD", mode="count")
        dm.apply(used, name, [x], [(mpf(1),)])
        assert skipped.used == value_only.used
        assert used.used > skipped.used


# Verifies: TST-006
def test_bounds_are_the_registered_rows() -> None:
    rows: dict[str, float] = {}
    for path in dm.REAL_FILES:
        rows |= {r["id"]: r["tolerance"]["abs"] for r in tomllib.loads(path.read_text())["vector"]}
    for backend, ops in dm.BOUND_ROWS.items():
        for op, rid in ops.items():
            assert dm.base_bounds()[backend][op] == rows[rid]


# Verifies: TST-006
def test_worst_mode_moves_each_operation_by_its_bound() -> None:
    x = mpf(3) / 7
    cr = dm.ModelArith("DD").fn("exp", x)
    up = dm.ModelArith("DD", mode="worst", signs=(1,)).fn("exp", x)
    down = dm.ModelArith("DD", mode="worst", signs=(-1,)).fn("exp", x)
    bound = dm.base_bounds()["DD"]["exp"]
    with mp.workprec(dm.WORK_PREC):
        rel_up = (up - cr) / cr / mpmath.ldexp(1, -dm.UNIT_BITS["DD"])
        rel_down = (cr - down) / cr / mpmath.ldexp(1, -dm.UNIT_BITS["DD"])
    assert abs(rel_up - bound) <= 1
    assert abs(rel_down - bound) <= 1


# Verifies: TST-006, NUM-035, API-007
def test_f64_conventions_are_the_adr_values() -> None:
    assert dc.f64_failures() == []
    for c in dc.CASES:
        if c.expected is not None:
            assert dc.evaluate(c, "F64").ok, c.cid


# Verifies: TST-006, NUM-035
def test_num035_acceptance_examples() -> None:
    text = " ".join(NUM_MD.read_text(encoding="utf-8").split())
    sqrt = re.search(r"sqrt at \+0 with dx = 0 gives ([^;)\s]+)", text)
    powf = re.search(r"powf\(-2, 3\) with dx = 1, dy = 0 gives ([^;)\s]+)", text)
    powi = re.search(r"powi\(0, 0\) gives ([^;)\s]+)", text)
    assert sqrt
    assert powf
    assert powi
    by_id = {c.cid: c for c in dc.CASES}
    for cid, comp, m in (("SQRT-ZERO", 0, sqrt), ("POWF-NEG-BASE", 0, powf),
                         ("POWI-ZERO-ZERO", 0, powi)):  # fmt: skip
        case = by_id[cid]
        assert case.expected is not None
        assert case.expected[comp] == m.group(1)
        assert dc.matches(m.group(1), dc.evaluate(case, "F64").derivs[comp])


# Verifies: TST-006
def test_double_double_differences_are_the_reported_findings() -> None:
    different = {c.cid for c in dc.CASES
                 if c.expected is not None and not dc.evaluate(c, "DD").ok}  # fmt: skip
    assert different == set(DD_DIFFERENT.split())
    assert any("issue #26" in f for f in dc.dd_findings())
    assert [c.cid for c in dc.CASES if c.expected is None] == ["SQRT-MINUS-ZERO"]


# Verifies: TST-006, NUM-035
@pytest.mark.parametrize("fn", dcp.FUNCTIONS, ids=lambda f: f.fid)
def test_compositions(fn: dcp.Function) -> None:
    for backend in dm.BACKENDS:
        m = dcp.measure(fn, backend, dcp.SMALL_POINTS)
        assert m.diff <= do.DIFF_REL
        assert m.dual <= dual_cli.COMPOSE_SANITY
        # Central differences agree to about eps^(2/3), well inside the step h itself.
        assert 0 < m.cd < dcp.cd_step(backend, mpf(1))


# Verifies: TST-006
def test_inverse_square_jacobian_is_that_of_the_attraction() -> None:
    # ADR-0013 writes "r/|r|^2 with its Jacobian 3 r r^T/r^5 - I/r^3": that Jacobian belongs to
    # -r/|r|^3; the Jacobian of +r/|r|^3 has the opposite sign (ROADMAP 11.1 finding).
    with mp.workprec(do.CHECK_PREC):
        r = [mpf(1) / 2, mpf(-1) / 3, mpf(2) / 5]
        jac = dcp.jac_isq(r)
        for j in range(3):

            def plus(t: mpf, j: int = j) -> mpf:
                w = list(r)
                w[j] = t
                return w[0] / mpmath.sqrt(sum(x * x for x in w)) ** 3

            assert abs(mpmath.diff(plus, r[j]) + jac[0][j]) <= do.DIFF_REL


# Verifies: TST-006
def test_table_text_is_deterministic(tmp_path: Path) -> None:
    head = dual_cli.header("0" * 64, "dual-tables --only sqrt --small", do.SMALL_POINTS)
    a = do.table_text(["sqrt"], dm.BACKENDS, do.SMALL_POINTS, head)
    assert a == do.table_text(["sqrt"], dm.BACKENDS, do.SMALL_POINTS, head)
    rows = [ln for ln in a.splitlines() if ln.startswith("sqrt,")]
    comps = sum(len(c.dirs) for b in dm.BACKENDS for c in do.grid("sqrt", b, do.SMALL_POINTS))
    assert len(rows) == comps
    out = tmp_path / "abs.csv"
    assert golden.main(["dual-tables", "--only", "abs", "--small", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert f"generator_source_sha256: {golden.source_sha256()}" in text


# Verifies: TST-006
def test_cli_modes_run() -> None:
    assert golden.main(["dual-model", "--only", "cbrt", "--small"]) == 0
    assert golden.main(["dual-conventions"]) == 0


# Verifies: TST-006
def test_powi_value_is_repeated_squaring() -> None:
    # Python floats and the 53-bit model both round every product correctly: the same bits.
    for case in do.grid("powi", "F64", do.SMALL_POINTS):
        x = case.args[0][0]
        on_floats = dm.powi_value(dm.FloatArith(), x, case.param)
        on_model = dm.powi_value(dm.ModelArith("F64"), mpf(x), case.param)
        assert on_floats == float(on_model)
    one = dm.FloatArith().num(1)
    assert dm.powi_value(dm.FloatArith(), one, dm.I32_MIN) == one
