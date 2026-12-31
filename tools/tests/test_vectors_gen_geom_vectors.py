# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the pre-registration of ADR-0020 (``vectors_gen geom-vectors``, ROADMAP 14.2).

Independent checks: the specification rows and the three golden tables regenerate exactly; the
model hash is current and covers the import closure; the thresholds follow from their definitions
(written out from the 14.1 note); every bound row's tolerance is its closed form rounded up and
sits on the note's leading term; the table inputs parse back, the double-double inputs are exact
word pairs and every stored Rotation input is canonical and within delta_max; exact columns of the
vector operations recomputed with exact rationals; the known answers by an independent Hamilton
product; the Dual closed forms against numerical differentiation; every bound holds on the model,
and planted errors are caught.
"""

from __future__ import annotations

import ast
import re
import signal
import tomllib
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import mpmath
import pytest
from mpmath import mp, mpf

from vectors_gen import geom_model as gm
from vectors_gen import geom_vectors as gv
from vectors_gen import golden

VECTORS = Path(__file__).resolve().parents[2] / "tests" / "vectors"
ROOT = VECTORS.parents[1]


def _rows() -> dict[str, dict[str, object]]:
    data = tomllib.loads((VECTORS / "geom.toml").read_text(encoding="utf-8"))
    return {r["id"]: r for r in data["vector"]}


def _tol(row: dict[str, object], key: str = "abs") -> float:
    tol = row["tolerance"]
    assert isinstance(tol, dict)
    return float(tol[key])


def _table(name: str) -> Iterator[list[str]]:
    lines = (gv.GOLDEN_DIR / name).read_text(encoding="utf-8").splitlines()
    data = [ln for ln in lines if ln and not ln.startswith("#")]
    for ln in data[1:]:
        yield ln.split(",")


def _groups(bk: str, text: str) -> list[list[mpf]]:
    return [[gv.parse_in(bk, x) for x in g.split(" ")] for g in text.split(";")]


# Verifies: TST-002, NUM-050, NUM-051, API-016
def test_geom_toml_specification_rows_regenerate() -> None:
    """The rows that need no model run are regenerated exactly (the rest by geom-vectors-verify)."""
    rows = _rows()
    for row in gv.spec_rows():
        assert rows[row["id"]] == row, row["id"]


# Verifies: TST-002, NUM-050, NUM-051
def test_geom_toml_records_the_current_model() -> None:
    sha = gv.model_sha256()
    computed = [r for r in _rows().values() if "Computed with" in str(r["source"])]
    assert computed
    for r in computed:
        assert sha in str(r["source"]), r["id"]


# Verifies: TST-006
def test_geom_model_files_are_the_import_closure() -> None:
    pkg = golden.PACKAGE_DIR

    def deps(name: str) -> set[str]:
        tree = ast.parse((pkg / name).read_text(encoding="utf-8"))
        out: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = node.module or ""
            if mod == "vectors_gen":
                out |= {f"{a.name}.py" for a in node.names}
            elif mod.startswith("vectors_gen."):
                out.add(f"{mod.split('.')[1]}.py")
        return out

    seen: set[str] = set()
    todo = ["geom_vectors.py"]
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo += sorted(deps(name))
    assert seen == set(gv.MODEL_FILES)


# Verifies: TST-006, NUM-050, NUM-051
def test_geom_tables_regenerate_and_check_mode_passes() -> None:
    for name in gv.TABLES:
        assert gv.table_findings(gv.GOLDEN_DIR / name) == []
        assert golden.main(["check", str(gv.GOLDEN_DIR / name)]) == 0


# Verifies: TST-006
def test_geom_tables_do_not_depend_on_the_callers_precision() -> None:
    """The pin check may run after a test that changed mpmath's global precision."""
    with mp.workprec(53):
        for name in gv.TABLES:
            assert gv.table_findings(gv.GOLDEN_DIR / name) == [], name


# Verifies: TST-006
def test_geom_dd_behaviour_inputs_keep_their_low_words() -> None:
    """A seeded double-double input carries a non-zero low word (106 bits, not 53)."""
    rows = {r[0]: r for r in _table(gv.BEHAVIOUR_TABLE) if r[3] == "DD"}
    words = rows["ERR-FROM-MATRIX-REFLECTION-ROW"][4].split(" ")
    assert any(w.split(":")[1] != (0.0).hex() for w in words)


# Verifies: TST-006
def test_geom_generated_by_is_the_merged_14_1_generator() -> None:
    """generated_by names the 14.1 merge, an ancestor on main, never a commit of this branch."""
    assert gv.GENERATED_BY.endswith("@460c312cce59d7132111432c7185d1b8693c7632")
    for row in _rows().values():
        if row["kind"] == "computed-reference":
            assert row["generated_by"] == gv.GENERATED_BY


# Verifies: TST-002, NUM-051
def test_geom_thresholds_follow_from_their_definitions() -> None:
    """tau_O = 2^10 eps, tau_B = 2^6 eps, tau_E = tau_T = 2^-26 and 2^-52 (the note, section 4)."""
    rows = _rows()
    eps = {"F64": Fraction(1, 2**53), "DD": Fraction(5, 2**106)}
    tau_e = {"F64": Fraction(1, 2**26), "DD": Fraction(1, 2**52)}
    for bk in gv.BACKENDS:
        assert Fraction(float(str(rows[f"GEOM-{bk}-TAU-O"]["value"]))) == 2**10 * eps[bk]
        assert Fraction(float(str(rows[f"GEOM-{bk}-TAU-B"]["value"]))) == 2**6 * eps[bk]
        for key in ("TAU-E", "TAU-T"):
            assert Fraction(float(str(rows[f"GEOM-{bk}-{key}"]["value"]))) == tau_e[bk]


# Verifies: TST-002, NUM-051
def test_geom_delta_max_row_is_the_closed_form_rounded_up() -> None:
    rows = _rows()
    with mp.workprec(gm.REF_BITS):
        for bk in gv.BACKENDS:
            p = gm.PARAMS[bk]
            nu = (1 + p.h) ** 2 - 1
            dm = ((1 + p.eps_div) / (1 - nu)) ** 2 - 1
            tol = mpf(_tol(rows[f"GEOM-{bk}-DELTA-MAX-BOUND"]))
            assert dm <= tol <= dm * (1 + mpf(10) ** -5), bk


#: Row keys whose closed form has a leading term in geom_model.first_order (the note, section 6).
LEADING = {
    "DOT": "dot", "CROSS-NORM": "cross_norm", "CROSS-COMPONENT": "cross_component",
    "NORM-SQ": "norm_sq", "NORM": "norm", "NORMALIZE": "normalize", "ANGLE": "angle",
    "THEN": "then", "TO-MATRIX-DIAG": "to_matrix_diag", "TO-MATRIX-OFF": "to_matrix_off",
    "APPLY": "apply", "APPLY-INVERSE": "apply", "FROM-AXIS-ANGLE": "from_axis_angle",
    "TO-AXIS-ANGLE": "to_axis_angle", "FROM-EULER": "from_euler",
    "TO-EULER-BETA-TB": "to_euler_beta_tb", "TO-EULER-BETA-PROPER": "to_euler_beta_proper",
    "BETWEEN-ANTI": "between_anti", "RATE": "rate",
}  # fmt: skip


# Verifies: TST-002, NUM-050, NUM-051
def test_geom_bound_rows_are_the_closed_forms_rounded_up() -> None:
    """Coefficient rows: the closed form rounded up to six digits, on its leading term."""
    rows = _rows()
    with mp.workprec(gm.REF_BITS):
        for bk in gv.BACKENDS:
            fo = gm.first_order(gm.PARAMS[bk])
            for key, kind in gv.ROW_KEYS.items():
                if kind == "target" or (bk == "DD" and key in gv.F64_ONLY):
                    continue
                row = rows[f"GEOM-{bk}-{key}-BOUND"]
                assert float(str(row["value"])) == 0
                if kind == "ratio":
                    assert _tol(row) == 1
                    continue
                cf = gv.coefficient(bk, key)
                tol = mpf(_tol(row))
                assert cf <= tol <= cf * (1 + mpf(10) ** -5), (bk, key)
                if key in LEADING:
                    assert abs(cf / fo[LEADING[key]] - 1) < mpf(10) ** -6, (bk, key)
                if key == "THEN-CHAIN8":
                    assert abs(cf / (8 * fo["then"]) - 1) < mpf(10) ** -6


# Verifies: TST-006, NUM-051
def test_geom_case_inputs_are_exact_and_stored_rotations_canonical() -> None:
    """Inputs parse back exactly; every stored Rotation input is canonical and within delta_max."""
    stored_ops = {"then": 2, "then_chain8": 2, "to_matrix": 1, "apply": 1, "apply_inverse": 1,
                  "to_axis_angle": 1, "to_euler_beta": 1, "to_euler_outer": 1,
                  "to_euler_degenerate": 1}  # fmt: skip
    seen = set()
    with mp.workprec(gm.REF_BITS):
        for op, bk, _, _, ins, _, _ in _table(gv.CASE_TABLE):
            groups = _groups(bk, ins)
            for g, text in zip(groups, ins.split(";"), strict=True):
                assert [gv.fmt_in(bk, x) for x in g] == text.split(" ")
            for q in groups[: stored_ops.get(op, 0)]:
                seen.add(op)
                assert len(q) == 4
                assert q[0] > 0
                assert abs(sum(c * c for c in q) - 1) <= gm.delta_max(gm.PARAMS[bk])
    assert seen == set(stored_ops)


def _dec(x: Fraction) -> mpf:
    return mpf(x.numerator) / mpf(x.denominator)


# Verifies: TST-006, NUM-050
def test_geom_vector_exact_columns_recomputed_with_rationals() -> None:
    """dot, cross and norm_sq exact columns against exact rationals of the inputs (40 digits)."""
    count = 0
    with mp.workprec(gm.REF_BITS):
        for op, bk, _, _, ins, exact, _ in _table(gv.CASE_TABLE):
            if op not in ("dot", "cross", "norm_sq"):
                continue
            g = [[Fraction(float.fromhex(x)) if bk == "F64" else
                  sum((Fraction(float.fromhex(w)) for w in x.split(":")), Fraction(0))
                  for x in grp.split(" ")] for grp in ins.split(";")]  # fmt: skip
            a = g[0]
            if op == "dot":
                want = [sum((x * y for x, y in zip(a, g[1], strict=True)), Fraction(0))]
            elif op == "norm_sq":
                want = [sum((x * x for x in a), Fraction(0))]
            else:
                b = g[1]
                want = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0]]  # fmt: skip
            for w, e in zip(want, exact.split(" "), strict=True):
                if w == 0:
                    assert mpf(e) == 0
                else:
                    assert abs(mpf(e) / _dec(w) - 1) <= mpf(10) ** -39, (op, bk)
            count += 1
    assert count == 2 * 3 * gv.SIZES["vector"]


def _hamilton(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    return (
        p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
        p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
        p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
        p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
    )


def _canon(q: tuple[int, ...]) -> tuple[int, ...]:
    for c in q:
        if c != 0:
            return q if c > 0 else tuple(-x for x in q)
    return q


# Verifies: TST-002, API-016, NUM-051
def test_geom_known_answers_by_an_independent_hamilton_product() -> None:
    """then of axis rotations by pi: q_b q_a in canonical sign (ADR-0020: a.then(b) = q_b q_a)."""
    beh = {bc.case: bc for bc in gv.behaviour_cases("F64")}
    x, y = (0, 1, 0, 0), (0, 0, 1, 0)
    assert beh["KA-THEN-X-THEN-Y"].expected == _canon(_hamilton(y, x))
    assert beh["KA-THEN-Y-THEN-X"].expected == _canon(_hamilton(x, y))
    # the kinematics keep the raw sign: 1/2 q (0, w) with q = -1, w = 2 e_x is -e_x
    assert beh["KA-RATE-RAW-SIGN"].expected == tuple(
        Fraction(c, 2) for c in _hamilton((-1, 0, 0, 0), (0, 2, 0, 0))
    )
    # between(e_i, -e_i): a rotation by pi about orthogonal(e_i), which maps e_i to -e_i
    for i, name in enumerate("XYZ"):
        q = beh[f"KA-BETWEEN-ANTI-{name}"].expected
        assert q[0] == 0
        assert sum(c * c for c in q) == 1
        assert q[1 + i] == 0


# Verifies: TST-002, API-016, NUM-050, NUM-051
def test_geom_behaviour_table_covers_every_error_and_sequence() -> None:
    for bk in gv.BACKENDS:
        rows = gv.behaviour_cases(bk)
        kinds = {bc.outcome for bc in rows}
        want = set(gv.ERRORS) - ({"OutOfRange"} if bk == "DD" else set())
        assert want <= kinds, bk
        if bk == "DD":
            assert "OutOfRange" not in kinds
        gimbal = {(bc.variant, bc.case.rsplit("-", 1)[-1]) for bc in rows
                  if bc.case.startswith("EULER-GIMBAL-")}  # fmt: skip
        assert {seq for seq, _ in gimbal} == set(gm.SEQUENCES)
        assert len(rows) == len({bc.case for bc in rows})
        assert gv.all_behaviour_findings(rows) == []


# Verifies: TST-002, API-016
def test_geom_planted_wrong_outcome_is_caught() -> None:
    bc = next(c for c in gv.behaviour_cases("F64") if c.case == "ERR-FROM-MATRIX-REFLECTION-Z")
    wrong = gv.BCase(bc.case, bc.op, bc.backend, bc.inputs, "NotOrthonormal")
    assert gv.behaviour_findings(gm.Binary64(), wrong)


# Verifies: TST-002, NUM-051, API-016
@pytest.mark.parametrize("fn", sorted(gv.DUAL_FUNCTIONS))
def test_geom_dual_exact_jacobians_match_numerical_differentiation(fn: str) -> None:
    """Each closed form against mpmath.diff of the exact function at the first DD point."""
    case = next(c for c in gv.dual_cases("DD") if c.function == fn)
    with mp.workprec(gm.REF_BITS):
        ins = case.inputs

        def f(k: int, r: int) -> mpf:
            def g(t: mpf) -> mpf:
                args = [list(x) for x in ins]
                if fn in ("APPLY", "ANGLE", "SHEPPERD"):
                    args[0][0] = t
                elif fn.startswith("EULER-"):
                    args[k][0] = t
                else:
                    args[0][k] = t
                return _exact_fn(fn, args)[r]

            base = ins[0][0] if fn in ("APPLY", "ANGLE", "SHEPPERD") else (
                ins[k][0] if fn.startswith("EULER-") else ins[0][k])  # fmt: skip
            return mpmath.diff(g, base)

        nvar, nout, _ = gv.DUAL_FUNCTIONS[fn]
        for r in range(nout):
            for k in range(nvar):
                assert abs(f(k, r) - case.jacobian[r][k]) < mpf(10) ** -60, (fn, r, k)


def _exact_fn(fn: str, args: list[list[mpf]]) -> list[mpf]:
    ex = gm.EX
    if fn == "APPLY":
        q = gm.from_axis_angle(ex, tuple(args[1]), args[0][0])
        return list(gm.apply(ex, q, tuple(args[2])))
    if fn.startswith("EULER-"):
        q = gm.from_euler(ex, fn.split("-")[1], args[0][0], args[1][0], args[2][0])
        return [x for row in gm.to_matrix(ex, q) for x in row]
    if fn == "ANGLE":
        t, u, w = args[0][0], args[1], args[2]
        b = tuple(mpmath.cos(t) * x + mpmath.sin(t) * y for x, y in zip(u, w, strict=True))
        return [gm.angle(ex, tuple(u), b)]
    if fn == "NORMALIZE":
        return list(gm.normalize(ex, tuple(args[0])))
    q = gm.from_axis_angle(ex, tuple(args[1]), args[0][0])
    return list(gm.from_matrix(ex, gm.to_matrix(ex, q), mpf(1)))


@pytest.fixture(scope="module")
def figures() -> gv.Figures:
    return gv.model_figures([c for bk in gv.BACKENDS for c in gv.cases(bk)])


# Verifies: TST-006, NUM-050, NUM-051
def test_geom_every_bound_holds_on_the_model_and_every_row_is_measured(
    figures: gv.Figures,
) -> None:
    assert figures.found == []
    for bk in gv.BACKENDS:
        for key in gv.ROW_KEYS:
            if bk == "DD" and key in gv.F64_ONLY:
                assert (bk, key) not in figures.counts
                continue
            assert figures.counts.get((bk, key), 0) > 0, (bk, key)
        with mp.workprec(gm.REF_BITS):
            assert figures.delta[bk] <= gm.delta_max(gm.PARAMS[bk])


# Verifies: TST-006, NUM-051
def test_geom_planted_bound_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Halving then's closed form makes the at-bound model exceed it."""
    real = gm.bound_then
    monkeypatch.setattr(gm, "bound_then", lambda p: real(p) / 2)
    then = [c for c in gv.cases("F64") if c.op == "then"]
    assert gv.model_figures(then).found


# Verifies: TST-006, NUM-051
def test_geom_planted_branch_error_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swapping between's branch test is caught by the variant check."""
    real = gm.between

    def swapped(ar: gm.Arith, u: gm.V3, v: gm.V3, tau_b: mpf) -> tuple[gm.Q4, bool]:
        return real(ar, u, v, 1 - tau_b)

    monkeypatch.setattr(gm, "between", swapped)
    rows = [c for c in gv.cases("F64") if c.op == "between" and c.variant == "main"][:4]
    assert gv.model_figures(rows).found


#: Wall-clock bound of the flipped-sign test (the bounded search fails in about a second).
FAIL_FAST_SECONDS = 60


# Verifies: TST-006, NUM-051
@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="needs POSIX SIGALRM")
def test_geom_flipped_cross_sign_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """A flipped cross-product sign (det M = -1) stops the E1-region search with an error.

    Before the bound the halving loop of from_matrix_cases never ended under this mutant.
    """
    real = gm.cross

    def flipped(ar: gm.Arith, a: gm.V3, b: gm.V3) -> gm.V3:
        x = real(ar, a, b)
        return (-x[0], -x[1], -x[2])

    monkeypatch.setattr(gm, "cross", flipped)

    def hung(signum: int, frame: object) -> None:
        msg = f"from_matrix_cases did not fail within {FAIL_FAST_SECONDS} s"
        raise TimeoutError(msg)

    # a hard bound of its own, so a regression fails instead of hanging CI (POSIX SIGALRM)
    old = signal.signal(signal.SIGALRM, hung)
    signal.alarm(FAIL_FAST_SECONDS)
    try:
        with mp.workprec(gm.REF_BITS), pytest.raises(RuntimeError, match="halvings"):
            gv.from_matrix_cases("F64")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# Verifies: API-016, NUM-051
def test_geom_triad_second_pair_rows_refuse_on_the_second_pair_only() -> None:
    """The SECOND rows' first pair alone is accepted, so the refusal comes from (v1, v2)."""
    for bk in gv.BACKENDS:
        rows = [c for c in gv.behaviour_cases(bk) if "SECOND" in c.case]
        assert {c.case for c in rows} == {
            "ERR-TRIAD-SECOND-EQUAL",
            "ERR-TRIAD-SECOND-OPPOSITE",
            "TRIAD-TAU-T-SECOND-HALF",
            "TRIAD-TAU-T-SECOND-TWICE",
        }
        for c in rows:
            u1, u2 = c.inputs[0], c.inputs[1]
            first_only = gv.BCase(c.case, c.op, bk, (u1, u2, u1, u2), "accepted")
            assert gv.behaviour_findings(gm.EX, first_only) == []
            assert gv.behaviour_findings(gm.EX, c) == []


# Verifies: API-016, NUM-051
def test_geom_mixed_fault_rows_pin_the_refusal_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ERR-ORDER- rows hold on the model; three planted order mutants are each caught.

    TRIAD checking its v pair first, from_matrix checking Improper before NotOrthonormal, and
    between checking v before u.
    """
    rows = [
        c for bk in gv.BACKENDS for c in gv.behaviour_cases(bk) if c.case.startswith("ERR-ORDER-")
    ]
    assert len(rows) == 2 * 17
    assert gv.all_behaviour_findings(rows) == []
    real = gm.triad

    def v_first(  # noqa: PLR0913, PLR0917 - triad's signature
        ar: gm.Arith, u1: gm.V3, u2: gm.V3, v1: gm.V3, v2: gm.V3, tau_t: mpf
    ) -> gm.Q4:
        return real(ar, v1, v2, u1, u2, tau_t)

    real_matrix, real_between = gm.from_matrix, gm.between

    def improper_first(ar: gm.Arith, m: gm.M3, tau_o: mpf) -> gm.Q4:
        if all(mpmath.isfinite(mpf(x)) for row in m for x in row):
            det = gm.dot(ar, m[0], gm.cross(ar, m[1], m[2]))
            if abs(mpf(ar.sub(det, ar.c(1)))) > tau_o:
                raise gm.GeomError("Improper")
        return real_matrix(ar, m, tau_o)

    def between_v_first(ar: gm.Arith, u: gm.V3, v: gm.V3, tau_b: mpf) -> tuple[gm.Q4, bool]:
        return real_between(ar, v, u, tau_b)

    for name, mutant, op in (
        ("triad", v_first, "from_vector_pairs"),
        ("from_matrix", improper_first, "from_matrix"),
        ("between", between_v_first, "between"),
    ):
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(gm, name, mutant)
            assert gv.all_behaviour_findings([c for c in rows if c.op == op]), name


# Verifies: TST-002, NUM-051
def test_geom_roadmap_and_adr_state_the_registered_row_count() -> None:
    n = len(_rows())
    roadmap = (ROOT / "docs" / "governance" / "ROADMAP.md").read_text(encoding="utf-8")
    adr = (ROOT / "docs" / "adr" / "0020-vectors-and-rotations.md").read_text(encoding="utf-8")
    got_r = re.search(r"`tests/vectors/geom.toml` \((\d+) rows\)", roadmap)
    got_a = re.search(r"`tests/vectors/geom.toml` \((\d+) rows\)", adr)
    assert got_r is not None
    assert got_a is not None
    assert int(got_r.group(1)) == n
    assert int(got_a.group(1)) == n
