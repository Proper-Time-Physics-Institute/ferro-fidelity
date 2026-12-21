# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the dual-number part of ``vectors_gen`` (ROADMAP 11.1; TST-006, ADR-0013).

Independent checks of the generator: every closed-form partial derivative and every composition
Jacobian against a numerical derivative of the function itself (a central difference at three
times the precision); the exact derivatives at two precisions; the grids deterministic, seeded per
operation and backend, inside the limits of their stated domains (powf's literal coefficient
argument y - 1 too), with exact cancellation of every multi-term rule where representable
directions allow it; the weights W against hand-computed ones (|d| for the double-double sin and
cos coefficients with absolute bounds, relative where sin's bound is relative). The calibration
model: every rule's correctly rounded error a few units of u (a wrong rule, planted by
monkeypatching, is caught at once); every base operation moved by exactly its registered bound in
its form (ulps in f64; relative, absolute, tan's 1 + tan^2, mul_add's |ab| + |c| and the relative
sin below pi/4 in double-double), the bounds read from the vector files; every sign pattern
enumerated up to the cap, and the worst case equal to the maximum over them; every double-double
rule strictly worse at the bounds than correctly rounded; a skipped term forms no coefficient. The
conventions of ADR-0013 D1 on the f64 and double-double models (the latter since the fix of issue
#26) equal the values transcribed from the ADR, and the three examples of NUM-035's acceptance are
read from ``docs/requirements/NUM.md`` itself. The pre-registration of ROADMAP 11.2
(``tests/vectors/dual.toml``): its specification rows regenerate exactly, its calibrated rows
record the current model hash, every operation, backend, convention case and composition has its
row, the constants ln 2 and ln 10 are the correct roundings, and each convention row's notes parse
back to its case. No numeric literal is an expected value (TST-001).
"""

from __future__ import annotations

import itertools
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
from vectors_gen import dual_vectors as dv

REPO = Path(__file__).resolve().parents[2]
NUM_MD = REPO / "docs" / "requirements" / "NUM.md"
#: Operations of the small parametrised tests (every operation in dual-verify).
OPS = list(do.OPS)
#: Rules with no rounded operation in their derivative (exact selections, signs and zeros).
NO_ARITHMETIC = frozenset({"neg", "abs", "floor", "round", "max", "min"})


# Verifies: TST-006, NUM-035
@pytest.mark.parametrize("name", OPS)
def test_partials_match_a_numerical_derivative(name: str) -> None:
    for backend in dm.BACKENDS:
        for case in do.grid(name, backend, dual_cli.DIFF_POINTS[1]):
            assert do.diff_crosscheck(case) <= do.DIFF_REL, (name, backend, case.index)


# Verifies: TST-006, NUM-035
@pytest.mark.parametrize("name", OPS)
def test_model_rules_round_correctly(name: str) -> None:
    forms = dm.POWF_FORMS if name == "powf" else (dm.POWF_RULE,)
    for backend in dm.BACKENDS:
        for form in forms:
            m = do.measure(name, backend, do.SMALL_POINTS, form)
            assert m.components > 0
            label = f"{name}[{form}]" if name == "powf" else name
            if (label, backend) in dual_cli.CR_EXEMPT:
                continue
            assert m.cr <= dual_cli.CR_SANITY, (name, backend, form, m.cr, m.cr_at)
            if backend == "DD" and name not in NO_ARITHMETIC:
                # Every double-double operation of the rule moves by its bound: strictly worse.
                assert m.worst > m.cr, (name, form)
            if name in NO_ARITHMETIC:
                assert m.worst == m.cr == 0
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
            dom = do.DOMAINS[name][backend]
            for case in do.grid(name, backend, do.POINTS):
                for hi, lo in case.args + tuple(p for d in case.dirs for p in d):
                    assert math.isfinite(hi)
                    if backend == "F64":
                        assert lo == 0.0
                    else:
                        assert abs(lo) <= _ulp(hi) / 2
                v = [do.value(p) for p in case.args]
                for x, (lo_lim, hi_lim) in zip(v, dom.limits, strict=True):
                    assert lo_lim <= x <= hi_lim, (name, backend, case.index, x)
                if name == "powf":  # the literal coefficient powf(x, y - 1) stays inside too
                    y_lo = do.DOMAINS["powf"][backend].limits[1][0]
                    assert v[1] - 1 >= y_lo - 1
                    assert v[1] - 1 >= -dom.limits[1][1]
                if name in ("asin", "acos", "atanh"):
                    assert abs(v[0]) < 1
                if name == "tan" and backend == "DD":  # ADR-0013 amended 2026-12-20
                    assert abs(math.tan(v[0])) <= do.TAN_DD_LIMIT


# Verifies: TST-006, NUM-035
def test_adopted_powf_rule_is_the_reuse_form() -> None:
    # ADR-0013 as amended 2026-12-20 (founder decision): y (powf(x, y)/x), x = 0 by D1. The default
    # grid and measurement use it; the literal form is only a reported comparison.
    assert dm.POWF_RULE == "reuse"
    assert dm.POWF_FORMS[0] == dm.POWF_RULE
    assert {c.param for c in do.grid("powf", "F64", do.SMALL_POINTS)} == {dm.POWF_RULE}
    # At x = 0 the reuse form must not divide by zero: the D1 limits hold (checked against the
    # ADR's values for every powf convention case by f64_failures, empty).
    powf_cases = [c for c in dc.CASES if c.op == "powf"]
    assert powf_cases
    assert all(c.param == dm.POWF_RULE for c in powf_cases)
    assert not [f for f in dc.f64_failures() if "POWF" in f]


# Verifies: TST-006, NUM-035
def test_dd_tan_limit_is_the_adr_s() -> None:
    # The limit is read from ADR-0013's amendment (not a literal here, TST-001): a silent change of
    # TAN_DD_LIMIT (wider or narrower) fails.
    adr = (REPO / "docs" / "adr" / "0013-dual-number-real-backend.md").read_text(encoding="utf-8")
    m = re.search(r"derivative's bound is stated only for \|tan x\| ≤ (\d+(?:\.\d+)?)\.", adr)
    assert m is not None
    assert float(m.group(1)) == do.TAN_DD_LIMIT


# Verifies: TST-006, NUM-035
def test_dd_tan_grid_is_inside_the_stated_derivative_domain() -> None:
    # The double-double tan derivative is stated for |tan x| <= TAN_DD_LIMIT only; the grid
    # still reaches both ends of that range (not vacuous).
    tans = [abs(math.tan(do.value(c.args[0]))) for c in do.grid("tan", "DD", do.POINTS)]
    assert max(tans) <= do.TAN_DD_LIMIT
    assert max(tans) > do.TAN_DD_LIMIT / 2
    assert min(tans) < do.TAN_DD_LIMIT / 2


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


# Verifies: TST-006, NUM-035, API-007
def test_double_double_differences_are_the_reported_findings() -> None:
    """The double-double differences from the ADR: none since the fix of issue #26 (PR #87)."""
    assert dc.failures("DD") == []
    for c in dc.CASES:
        assert c.expected is not None, c.cid
        assert dc.evaluate(c, "DD").ok, c.cid
    # The non-finite paths are recorded (they pass a division by zero or an infinite operand).
    assert "SQRT-ZERO" in dc.nonfinite_cases()
    # Every case is decided since ADR-0013's amendment of 2026-12-20 (sqrt at -0 as at +0).
    assert dc.undecided() == []


# Verifies: TST-006, NUM-035
@pytest.mark.parametrize("fn", dcp.FUNCTIONS, ids=lambda f: f.fid)
def test_compositions(fn: dcp.Function) -> None:
    for backend in dm.BACKENDS:
        m = dcp.measure(fn, backend, dcp.SMALL_POINTS)
        assert m.diff <= do.DIFF_REL
        assert m.dual <= dual_cli.COMPOSE_SANITY
        # Central differences agree to about eps^(2/3), well inside the step h itself.
        # h^2 = eps^(2/3), eps = 2^(1 - precision), derived here independently of cd_step.
        with mp.workprec(dm.WORK_PREC):
            h2 = mpmath.cbrt(mpmath.ldexp(1, 1 - dm.PREC[backend])) ** 2
        assert 0 < m.cd < dcp.CD_FACTOR * h2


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

            assert abs(do.numeric_derivative(plus, r[j]) + jac[0][j]) <= do.DIFF_REL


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


def _half_ulp106(x: mpf) -> mpf:
    with mp.workprec(dm.WORK_PREC):
        _, e = mpmath.frexp(x)
        return mpmath.ldexp(1, int(e) - 107)


def _moved(kind: str, sign: int, *args: mpf) -> mpf:
    A = dm.ModelArith("DD", mode="worst", signs=(sign,))
    if kind == "mul_add":
        return A.mul_add(*args)
    return A.fn(kind, *args)


U2 = mpmath.ldexp(1, -dm.UNIT_BITS["DD"])


def _check_offset(kind: str, args: tuple[mpf, ...], offset: mpf) -> None:
    """Moved by +-offset exactly, then rounded to 106 bits."""
    with mp.workprec(dm.WORK_PREC):
        exact = (args[0] * args[1] + args[2]) if kind == "mul_add" else dm.exact_fn(kind, args)
        for s in (1, -1):
            target = exact + s * offset
            assert abs(_moved(kind, s, *args) - target) <= _half_ulp106(target), (kind, s)


# Verifies: TST-006
def test_double_double_kinds_move_by_their_bound_in_their_form() -> None:
    b = dm.base_bounds()["DD"]
    with mp.workprec(dm.WORK_PREC):
        # tan: error/(1 + tan^2) (near a pole, where the form matters).
        x = mpf(3) / 2
        t = dm.exact_fn("tan", [x])
        _check_offset("tan", (x,), b["tan"] * U2 * (1 + t * t))
        # mul_add: error/(|ab| + |c|), with ab + c cancelling.
        a, c = mpf(3) / 7, mpf(-1) / 2
        m = mpf(7) / 6
        _check_offset("mul_add", (a, m, c), b["mul_add"] * U2 * (abs(a * m) + abs(c)))
        # Absolute kinds (sin above pi/4), at arguments where the value is far from 1.
        absolute = (
            ("sin", (mpf(3),)),
            ("cos", (mpf(3) / 2,)),
            ("asin", (mpf(1) / 16,)),
            ("acos", (mpf(999) / 1000,)),
            ("atan2", (mpf(1) / 32, mpf(1))),
        )
        for kind, arg in absolute:
            _check_offset(kind, arg, b[kind] * U2)
        # sin below pi/4: relative, by the SIN-SMALL row.
        x = mpf(1) / 2
        _check_offset("sin", (x,), b["sin_small"] * U2 * dm.exact_fn("sin", [x]))
        # A relative kind.
        x = mpf(5) / 3
        _check_offset("exp", (x,), b["exp"] * U2 * dm.exact_fn("exp", [x]))


# Verifies: TST-006
def test_f64_functions_move_by_their_ulp_bound() -> None:
    for kind, x in (("exp", mpf(5) / 3), ("asin", mpf(1) / 3), ("tanh", mpf(7) / 4)):
        cr = dm.ModelArith("F64").fn(kind, x)
        bound = dm.base_bounds()["F64"][kind]
        for s in (1, -1):
            moved = dm.ModelArith("F64", mode="worst", signs=(s,)).fn(kind, x)
            with mp.workprec(dm.WORK_PREC):
                assert (moved - cr) == s * bound * dm.ulp53(cr), (kind, s)


# Verifies: TST-006
def test_sign_patterns_enumerate_every_pattern_up_to_the_cap() -> None:
    cap = 8
    for k in range(cap + 1):
        pats = list(dm.sign_patterns(k, cap=cap))
        assert len(set(pats)) == len(pats) == 1 << k
        assert all(len(p) == k and set(p) <= {1, -1} for p in pats)
    extra = 5
    assert len(list(dm.sign_patterns(cap + 1, cap=cap, extra=extra))) == 3 + extra


# Verifies: TST-006
def test_worst_component_is_the_maximum_over_every_pattern() -> None:
    for name in ("atan2", "tanh", "div"):
        case = do.grid(name, "DD", 1)[0]
        vals = [do.value(a) for a in case.args]
        for comp in range(len(case.dirs)):
            d = [do.value(p) for p in case.dirs[comp]]
            exact, _ = do.exact_derivative(case, comp, do.PREC)
            _, worst, _ = dm.worst_component("DD", name, vals, d, case.param, exact)
            counter = dm.ModelArith("DD", mode="count")
            dm.apply(counter, name, vals, [d], case.param)
            best = mpf(0)
            for signs in itertools.product((1, -1), repeat=counter.used):
                r = dm.apply(dm.ModelArith("DD", mode="worst", signs=signs), name, vals, [d])
                with mp.workprec(dm.WORK_PREC):
                    best = max(best, abs(r.derivs[0] - exact))
            assert worst == best, (name, comp)


# Verifies: TST-006, NUM-035
def test_weights_by_hand() -> None:
    with mp.workprec(do.PREC):
        for case in do.grid("mul", "F64", 2):
            x, y = (do.value(a) for a in case.args)
            for comp, dirs in enumerate(case.dirs):
                dx, dy = (do.value(p) for p in dirs)
                assert do.exact_derivative(case, comp, do.PREC)[1] == abs(y * dx) + abs(x * dy)
        for backend in dm.BACKENDS:
            for case in do.grid("sin", backend, 2):
                x = do.value(case.args[0])
                for comp, dirs in enumerate(case.dirs):
                    dx = do.value(dirs[0])
                    w = do.exact_derivative(case, comp, do.PREC)[1]
                    # Double-double: cos has an absolute bound, so w = |dx| (c = 1).
                    assert w == (abs(dx) if backend == "DD" else abs(mpmath.cos(x) * dx))
        # Double-double cos: the coefficient sin(x) is relative below pi/4, absolute above.
        for case in do.grid("cos", "DD", do.POINTS):
            x = do.value(case.args[0])
            dx = do.value(case.dirs[0][0])
            w = do.exact_derivative(case, 0, do.PREC)[1]
            small = abs(x) <= mpmath.pi / 4
            assert w == (abs(mpmath.sin(x) * dx) if small else abs(dx))


# ---------------------------------------------------------------------------------- ROADMAP 11.2
def _dual_rows() -> dict[str, dict[str, object]]:
    data = tomllib.loads(dv.VECTOR_FILE.read_text(encoding="utf-8"))
    return {str(r["id"]): r for r in data["vector"]}


# Verifies: TST-002, NUM-034, NUM-035, API-007
def test_dual_toml_specification_rows_regenerate() -> None:
    """The rows that need no model run are regenerated exactly (the rest by dual-verify)."""
    rows = _dual_rows()
    dd_k = {vid: float(r["tolerance"]["abs"]) for vid, r in rows.items()  # type: ignore[index]
            if vid.endswith("-DERIV-NORM-ERR")}  # fmt: skip
    for row in dv.spec_rows(dd_k):
        assert rows[row["id"]] == row, row["id"]


# Verifies: TST-002, NUM-035
def test_dual_toml_records_the_current_model() -> None:
    sha = dv.model_sha256()
    calibrated = [r for r in _dual_rows().values() if "Calibrated on" in str(r["source"])]
    assert calibrated
    for r in calibrated:
        assert sha in str(r["source"]), r["id"]


# Verifies: TST-002, NUM-034, NUM-035, API-007
def test_dual_toml_has_every_row() -> None:
    ids = set(_dual_rows())
    for b in dm.BACKENDS:
        assert f"DUAL-{b}-VALUE-BITS-MISMATCHES" in ids
        for name in do.OPS:
            assert f"DUAL-{b}-{dv.op_id(name)}-DERIV-NORM-ERR" in ids, name
        for fn in dcp.FUNCTIONS:
            assert f"DUAL-{b}-{fn.fid}-JAC-ERR" in ids
            assert f"DUAL-{b}-{fn.fid}-CD-DEV" in ids
    for c in dc.CASES:
        assert f"DUAL-CONV-{c.cid}" in ids
    # The names ADR-0013 and NUM-035 use for rows are among them.
    for named in ("DUAL-CONV-POWI-MIN", "DUAL-CONV-SQRT-MINUS-ZERO"):
        assert named in ids
    assert len(ids) == len(_dual_rows())


# Verifies: TST-002, NUM-035
def test_dual_toml_sampled_rows_say_lower_bound() -> None:
    """A row whose at-bound figure comes from sampled sign patterns says so (review of #83)."""
    for r in _dual_rows().values():
        composition = str(r["id"]).endswith(("-JAC-ERR", "-CD-DEV"))  # always sampled
        sampled = "sign-sampled" in str(r["notes"]) or composition
        assert sampled == ("lower bound" in str(r["tolerance_rationale"])), r["id"]


# Verifies: TST-002, NUM-035
def test_dual_toml_constants_are_the_roundings() -> None:
    rows = _dual_rows()
    with mp.workprec(512):
        for name, exact in (("LN2", mpmath.log(2)), ("LN10", mpmath.log(10))):
            hi = float(str(rows[f"DUAL-DD-{name}-HI"]["value"]))
            lo = float(str(rows[f"DUAL-DD-{name}-LO"]["value"]))
            assert float(str(rows[f"DUAL-F64-{name}"]["value"])) == hi
            assert hi == float(exact)
            assert lo == float(exact - mpf(hi))
            # The pair is ln to about 2^-106 relative, the double-double unit.
            assert abs(mpf(hi) + mpf(lo) - exact) <= mpmath.ldexp(abs(exact), -dm.UNIT_BITS["DD"])


# Verifies: TST-002, API-007
def test_dual_toml_convention_notes_parse_back() -> None:
    """Each DUAL-CONV row's notes give its case in a form the crate's test can parse (11.3)."""
    rows = _dual_rows()
    pat = re.compile(r"op = (\w+); args = \[([^\]]*)\]; dirs = \[([^\]]*)\];"
                     r"(?: param = (-?\d+);)? expected = \[([^\]]*)\]"
                     r"(?:; dd_within = \[([^\]]*)\])?")  # fmt: skip
    for c in dc.CASES:
        m = pat.search(str(rows[f"DUAL-CONV-{c.cid}"]["notes"]))
        assert m, c.cid
        assert m.group(1) == c.op
        args = tuple(float.fromhex(t) for t in m.group(2).split(", "))
        assert all((a == b or (math.isnan(a) and math.isnan(b))) and
                   math.copysign(1, a) == math.copysign(1, b)
                   for a, b in zip(args, c.args, strict=True)), c.cid  # fmt: skip
        dirs = tuple(tuple(float.fromhex(t) for t in comp.split(", "))
                     for comp in m.group(3).split("; "))  # fmt: skip
        assert dirs == c.dirs, c.cid
        assert (m.group(4) is not None) == (c.op == "powi")
        if c.op == "powi":
            assert int(m.group(4)) == c.param
        assert tuple(m.group(5).split(", ")) == c.expected
        within = dv.dd_within(c)
        if m.group(6) is None:
            assert set(within) == {"exact"}, c.cid
        else:
            assert m.group(6).split(", ") == within, c.cid


# Verifies: TST-002, NUM-035
def test_dual_toml_bounds_follow_the_calibration_convention() -> None:
    """Each calibrated k is up(MARGIN x figure (+ floor)) for the figure its notes print.

    The notes print figures to three significant digits, so the test allows the figure anywhere
    in its printed interval and requires k between the two roundings: a k raised or lowered by
    hand, a changed MARGIN or a changed rounding rule is caught without rerunning the model.
    """

    def interval(text: str) -> tuple[float, float]:
        digits = len(text.replace("-", "").replace(".", "").split("e")[0].lstrip("0"))
        exp = math.floor(math.log10(float(text))) if float(text) else 0
        half = float(mpf(10) ** (exp - digits + 1) / 2) if float(text) else 0.0
        return float(text) - half, float(text) + half

    num = r"([0-9][0-9.e+-]*)"
    worst_pat = re.compile(rf"at the bounds {num}[ ,]")
    floor_pat = re.compile(rf"floor {num},")
    checked = 0
    for vid, r in _dual_rows().items():
        if not vid.endswith(("-DERIV-NORM-ERR", "-JAC-ERR", "-CD-DEV")):
            continue
        m = worst_pat.search(str(r["notes"]))
        assert m, vid
        lo, hi = interval(m.group(1))
        lo, hi = dv.MARGIN * lo, dv.MARGIN * hi
        if vid.endswith("-CD-DEV"):
            f = floor_pat.search(str(r["notes"]))
            assert f, vid
            flo, fhi = interval(f.group(1))
            lo, hi = lo + flo, hi + fhi
        k = float(r["tolerance"]["abs"])  # type: ignore[index]
        assert dv.up(lo) <= k <= dv.up(hi), (vid, k, lo, hi)
        assert float(f"{k:.2g}") == k, vid  # two significant digits
        checked += 1
    assert checked == len(do.OPS) * len(dm.BACKENDS) + 2 * len(dcp.FUNCTIONS) * len(dm.BACKENDS)


# Verifies: TST-002, NUM-035, API-007
def test_dd_convention_inexact_components_match_the_rust_probe() -> None:
    """The model's inexact double-double components are those the Rust probe found inexact, and
    the probe's value is within the registered k of the named derivative row (review of 11.2)."""
    assert dc.dd_inexact() == set(dc.DD_RUST_PROBE)
    rows = _dual_rows()
    by_id = {c.cid: c for c in dc.CASES}
    unit = mpmath.ldexp(1, -dm.UNIT_BITS["DD"])
    for (cid, j), (hi, lo) in dc.DD_RUST_PROBE.items():
        case = by_id[cid]
        assert case.expected is not None
        vid = dv.dd_within(case)[j]
        with mp.workprec(dm.WORK_PREC):
            expected = mpf(case.expected[j])
            got = mpf(hi) + mpf(lo)
            assert got != expected  # not exact in double-double
            k = mpf(rows[vid]["tolerance"]["abs"])  # type: ignore[index]
            assert abs(got - expected) <= k * unit * abs(expected), cid
        assert vid in str(rows[f"DUAL-CONV-{cid}"]["quantity"])
        # f64 is exact on the same case.
        assert dc.matches(case.expected[j], dc.component(case, "F64", j)[0])


# Verifies: TST-002, NUM-035
def test_dual_toml_margin_is_the_adr_s() -> None:
    """MARGIN is read from ADR-0013's amendment of 2026-12-21, not from the generator."""
    text = " ".join((REPO / "docs/adr/0013-dual-number-real-backend.md").read_text().split())
    m = re.search(r"k_FN = (\d+) times the calibration model", text)
    assert m
    assert int(m.group(1)) == dv.MARGIN


# Verifies: TST-002, NUM-035
@pytest.mark.parametrize(("name", "backend"), [("ln", "F64"), ("mul", "DD"), ("tanh", "DD")])
def test_dual_toml_k_recomputed_from_the_model(name: str, backend: str) -> None:
    """A few k recomputed from the model output (dual-verify regenerates all of them)."""
    m = do.measure(name, backend, do.POINTS)
    row = _dual_rows()[dv.deriv_row_id(backend, name)]
    assert float(row["tolerance"]["abs"]) == dv.up(dv.MARGIN * float(m.worst))  # type: ignore[index]


# Verifies: TST-002, NUM-035
def test_dual_toml_composition_rows_recomputed_at_the_bounds() -> None:
    fn = dcp.FUNCTIONS[0]
    rows = _dual_rows()
    for backend in dm.BACKENDS:
        m = dcp.measure_at_bounds(fn, backend, dcp.POINTS)
        jac = rows[f"DUAL-{backend}-{fn.fid}-JAC-ERR"]["tolerance"]["abs"]  # type: ignore[index]
        cd = rows[f"DUAL-{backend}-{fn.fid}-CD-DEV"]["tolerance"]["abs"]  # type: ignore[index]
        assert float(jac) == dv.up(dv.MARGIN * float(m.dual))
        assert float(cd) == dv.up(dv.MARGIN * float(m.cd) + float(m.floor))
        assert m.dual >= m.dual_cr  # the patterns include the correctly rounded evaluation
        assert m.floor > 0
