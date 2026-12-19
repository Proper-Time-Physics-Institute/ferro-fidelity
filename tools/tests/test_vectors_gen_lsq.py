# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Tests for the least-squares part of ``vectors_gen`` (ROADMAP 7.1; TST-006, ADR-0011).

The generator's problems, references, NIST certificate check, calibration model and numerical
check of ADR-0011 Appendix A are tested on the pytest subset of the problems (``small``); the CI
step ``vectors_gen lsq-verify`` runs the full set. Independent checks: exact rational ranks and
Cholesky factors against their constructions, the Pascal factor against the binomial
coefficients, the 1-2-1 eigenvalues against their closed form, the AR(1) Cholesky factor against
its closed form, the backward error against the singular values of the full m x (n + m) matrix,
the f64 model against mpmath at 53 bits, the NIST hashes recorded in ADR-0011. The tests never use
the network: the NIST tests read the committed data sets (``tests/vectors/nist-strd/``) with
their SHA-256 pins enforced, so a changed file fails. No numeric literal is an expected value
(TST-001).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path

import pytest
from mpmath import mp, mpf

from vectors_gen import golden, lsq_appendix, lsq_figures, lsq_nist, lsq_tables, lsq_vectors
from vectors_gen import lsq_model as model
from vectors_gen import lsq_problems as probs
from vectors_gen import lsq_reference as ref
from vectors_gen.sampling import make_rng, uniform

TOOLS = Path(__file__).resolve().parent.parent
ADR = TOOLS.parent / "docs" / "adr" / "0011-least-squares.md"
PREC, CHECK, DIGITS = golden.DEFAULT_PREC, golden.DEFAULT_CHECK_PREC, golden.DEFAULT_DIGITS
BOTH = ("F64", "DD")


def _small_runs() -> Iterator[lsq_tables.Registered]:
    """The registered runs of the pytest subset, without the slow double-double m = 512 runs."""
    for reg in lsq_tables.registered_runs(small=True):
        p = reg.problem
        if isinstance(p, probs.LsqProblem) and reg.precision == "DD" and p.m > 128:
            continue
        yield reg


@pytest.fixture(scope="module")
def runs() -> list[tuple[lsq_tables.Registered, lsq_tables.Run]]:
    return [(reg, lsq_tables.execute(reg)) for reg in _small_runs()]


@pytest.fixture(scope="module")
def nist_texts() -> dict[str, str]:
    # the committed files; a pin mismatch raises (the tests fail)
    return {ds.name: lsq_nist.load(ds).decode("utf-8") for ds in lsq_nist.DATASETS}


# --- the calibration model --------------------------------------------------------------------


# Verifies: TST-006, NUM-021
def test_f64_model_equals_mpmath_at_53_bits() -> None:
    p = probs.well_problems(((20, 5),))[4]
    floats = model.solve_lsq("F64", p.m, p.n, p.a, p.b)
    mp53 = model.solve_lsq("F64", p.m, p.n, p.a, p.b, arith=model.MpArith("F64"))
    assert [Fraction(v) for v in floats.x] == [model.mpf_fraction(v) for v in mp53.x]
    assert (floats.status, floats.rank, floats.ops) == (mp53.status, mp53.rank, mp53.ops)
    assert Fraction(floats.cond_estimate) == model.mpf_fraction(mp53.cond_estimate)


# Verifies: TST-006, NUM-021
def test_underflow_and_overflow_monitors_see_their_events() -> None:
    f = model.F64()
    tiny = math.ldexp(1.0, -600)
    f.mul(tiny, tiny)
    f.mul(math.ldexp(1.0, model.UNDERFLOW_LOG2["F64"] + 2), math.ldexp(1.0, -10))
    assert f.underflows == 2
    f.mul(math.ldexp(1.0, 1000), math.ldexp(1.0, 100))
    assert f.overflows == 1
    d = model.MpArith("DD")
    d.mul(d.num(math.ldexp(1.0, -500)), d.num(math.ldexp(1.0, -480)))
    assert d.underflows == 1
    d.mul(d.num(math.ldexp(1.0, -400)), d.num(math.ldexp(1.0, -400)))
    assert d.underflows == 1
    assert f.ops == 3
    assert d.ops == 2


# Verifies: TST-006, NUM-021, NUM-024, NUM-025
def test_no_registered_run_of_the_subset_underflows(
    runs: list[tuple[lsq_tables.Registered, lsq_tables.Run]],
) -> None:
    assert lsq_tables.underflow_findings(runs) == []
    assert lsq_tables.equilibration_findings(runs) == []
    assert len(runs) > len(lsq_tables.FAMILY_TABLES)


# Verifies: NUM-021
def test_operation_counts_are_within_the_ops_bound(
    runs: list[tuple[lsq_tables.Registered, lsq_tables.Run]],
) -> None:
    for reg, run in runs:
        if isinstance(run, model.LsqRun) and run.ops_formula:
            bound = model.ops_bound(run.rows_used, reg.problem.n, run.ops_formula)
            assert run.ops <= bound, reg.run_id


# Verifies: NUM-021
def test_model_backward_errors_are_within_gamma_nt(
    runs: list[tuple[lsq_tables.Registered, lsq_tables.Run]],
) -> None:
    checked = 0
    for reg, run in runs:
        p = reg.problem
        if isinstance(run, model.LsqRun) and isinstance(p, probs.LsqProblem) and p.m <= 30:
            value, same_d = lsq_tables.backward_ratio(p, run)
            assert same_d, reg.run_id
            if mp.isfinite(value):
                assert value <= 1, reg.run_id
                checked += 1
    assert checked > 0


# Verifies: NUM-022
def test_estimator_is_a_lower_estimate_of_kappa1(
    runs: list[tuple[lsq_tables.Registered, lsq_tables.Run]],
) -> None:
    for reg, run in runs:
        if isinstance(run, model.LsqRun) and run.rank:
            slack = 1 + 4 * run.rank * run.rank * model.UNIT_ROUNDOFF[run.precision]
            with mp.workprec(PREC):
                limit = run.kappa1_r * mpf(slack.numerator) / slack.denominator
                assert run.cond_estimate <= limit, reg.run_id
            assert 1 <= run.estimator_iterations <= model.ESTIMATOR_MAX_ITER


# Verifies: NUM-022
def test_rankdef_exact_ranks_and_model_ranks() -> None:
    expected = {"SUM": 4, "DUP": 4, "ZERO": 4, "ZW": 3}
    for p in probs.rankdef_problems():
        rows = [i for i in range(p.m) if p.weights is None or probs.dd_value(p.weights[i]) > 0]
        cols = [[probs.dd_value(p.a[j * p.m + i]) for i in rows] for j in range(p.n)]
        kind = p.name.split("-")[1]
        assert probs.exact_rank(cols) == expected[kind]
        for prec in BOTH:
            run = model.solve_lsq(prec, p.m, p.n, p.a, p.b, weights=p.weights)
            assert run.status == "RankDeficient"
            assert run.rank == expected[kind]
            assert all(run.x[j] == 0 for j in run.pivots[run.rank :])


# Verifies: NUM-022
def test_kahan_pivots_above_tau_while_sigma_min_is_below() -> None:
    for p in probs.kahan_problems():
        run = model.solve_lsq(p.precision, p.m, p.n, p.a, p.b)
        with mp.workprec(PREC):
            r11 = abs(mpf(run.r_factor[0][0]))
            tau = mpf(model.default_rank_tol(p.m, p.n, p.precision))
            pivots = [abs(mpf(run.r_factor[j][j])) / r11 for j in range(p.n)]
            ratio = ref.sigma_ratio(p.a, p.m, p.n)
            # the column order is kept and the pivots decrease to just above tau_r (< 10 tau_r)
            assert run.pivots == list(range(p.n))
            assert all(a > b for a, b in itertools.pairwise(pivots))
            assert tau < pivots[-1] < 10 * tau
            # yet the matrix is numerically singular far beyond tau_r: C1 cannot see it
            assert ratio < tau * mpf(10) ** -6
            # the pivot ratio underestimates kappa_2 by more than 10^6; D1 does not (factor < n)
            assert (1 / ratio) / (1 / pivots[-1]) > mpf(10) ** 6
            assert 1 / ratio <= p.n * run.cond_estimate
            assert run.cond_estimate <= 1 / ratio
            assert (run.rank, run.status) == (p.n, "IllConditioned")
            assert run.cond_estimate * run.eps_t >= 1 / mpf(2)


# Verifies: NUM-022
def test_nearrank_ratios_and_model_ranks() -> None:
    for p in probs.nearrank_problems(((20, 5),)):
        run = model.solve_lsq(p.precision, p.m, p.n, p.a, p.b)
        assert run.rank == (p.n if "-FULL-" in p.name else p.n - 1), p.name


# Verifies: NUM-021
def test_equilibration_exponents_agree_in_the_model_and_the_reference() -> None:
    for k in range(-5, 6):
        edge = Fraction(9, 4) * Fraction(4) ** k  # norm^2 at the boundary norm = (3/2) 2^k
        assert ref.exponent_from_square(edge) == k + 1  # scaled norm 3/4
        assert ref.exponent_from_square(edge * (1 - Fraction(1, 1000))) == k  # just below 3/2
        for q in (edge, edge * (1 - Fraction(1, 1000)), Fraction(4) ** k, 2 * Fraction(4) ** k):
            norm = mpf(q.numerator) / q.denominator
            with mp.workprec(256):
                e_model = model.equilibration_exponent(mp.sqrt(norm))
            assert ref.exponent_from_square(q) == e_model
    assert model.equilibration_exponent(0.0) == ref.exponent_from_square(Fraction(0)) == 0


# --- references -------------------------------------------------------------------------------


# Verifies: NUM-021
def test_backward_error_equals_the_full_singular_value_formula() -> None:
    p = probs.well_problems(((20, 5),))[2]
    sp = ref.scaled_problem(p, PREC)
    run = model.solve_lsq("F64", p.m, p.n, p.a, p.b)
    with mp.workprec(PREC):
        y = [mpf(v) for v in run.x_scaled]
        perm = run.pivots
        cols = [sp.cols[j] for j in perm]
        eta = ref.backward_error(cols, sp.b, y)
        r = [sp.b[i] - mp.fsum(cols[j][i] * y[j] for j in range(p.n)) for i in range(p.m)]
        nr2, ny2 = mp.fsum(v * v for v in r), mp.fsum(v * v for v in y)
        phi = mp.sqrt(ny2 / (1 + ny2) * nr2 / ny2)
        big = mp.matrix(p.m, p.n + p.m)
        for i in range(p.m):
            for j in range(p.n):
                big[i, j] = cols[j][i]
            for k in range(p.m):
                big[i, p.n + k] = phi * ((1 if i == k else 0) - r[i] * r[k] / nr2)
        brute = min(phi, *mp.svd_r(big, compute_uv=False))
        assert abs(eta - brute) <= brute * mpf(2) ** (-PREC // 2)
        unit = eta / mp.sqrt(mp.fsum(v * v for c in cols for v in c) + mp.fsum(v * v for v in sp.b))
        g = model.gamma(model.n_total(p.m, p.n), "F64")
        assert unit <= mpf(g.numerator) / g.denominator


# Verifies: NUM-021
def test_forward_and_residual_errors_within_their_units() -> None:
    for p in probs.well_problems(((20, 5),)):
        r = ref.lsq_reference(p, PREC, CHECK, DIGITS)
        run = model.solve_lsq(p.precision, p.m, p.n, p.a, p.b)
        e = model.eps_t(p.m, p.n, p.precision)
        with mp.workprec(PREC):
            if r.kappa2 * e >= 1:
                continue
            xs_hat = [mpf(v) * mpf(2) ** ex for v, ex in zip(run.x, r.exps, strict=True)]
            xs_ref = [mpf(v) * mpf(2) ** ex for v, ex in zip(r.x, r.exps, strict=True)]
            err = mp.sqrt(mp.fsum((a - b) ** 2 for a, b in zip(xs_hat, xs_ref, strict=True)))
            wx = ref.forward_unit(r.kappa2, e, r.norm_r, r.norm_as, r.norm_xs)
            assert err / r.norm_xs <= wx, p.name
            rres = [mpf(v) for v in r.r]
            dres = mp.sqrt(mp.fsum((mpf(a) - b) ** 2 for a, b in zip(run.residuals, rres,
                                                                      strict=True)))  # fmt: skip
            g = model.gamma(p.n + 1, p.precision)
            gq = mpf(g.numerator) / g.denominator
            ur = ref.residual_unit(
                r.kappa2, e, n=p.n, gamma_n1=gq, norm_b=r.norm_b, norm_as=r.norm_as,
                norm_xs=r.norm_xs,
            )  # fmt: skip
            assert dres <= ur, p.name


# Verifies: TST-006, NUM-021
def test_reference_disagreement_fails() -> None:
    with mp.workprec(PREC), pytest.raises(ref.ReferenceError):
        ref._agree("x", [[mpf(1)], [mpf(1) + mpf(10) ** -40]], DIGITS, floor=False)
    assert ref._agree("r", [[mpf(10) ** -60], [mpf(0)]], DIGITS, floor=True, scale=mpf(1)) == ["0"]


# Verifies: NUM-024
def test_pascal_factor_is_binomial_and_breakdowns_are_exact() -> None:
    for p in probs.chol_problems(small=True):
        cr = ref.chol_reference(p, PREC, CHECK, DIGITS)
        run = model.cholesky(p.precision if p.precision != "BOTH" else "F64", p.a, p.n)
        if "PASCAL" in p.name:
            k = 0
            for j in range(p.n):
                for i in range(j + 1):
                    assert Fraction(cr.r[k]) == math.comb(j, i)
                    k += 1
        if "INDEF" in p.name or "ZEROPIV" in p.name:
            found = re.search(r"breakdown at column (\d+)", p.note)
            assert found is not None
            col = int(found.group(1))
            assert cr.breakdown == col
            assert (run.status, run.column) == ("NotPositiveDefinite", col)
        if "THM107" in p.name:
            g = model.gamma(p.n + 1, p.precision)
            gq = mpf(g.numerator) / g.denominator
            assert cr.lambda_min_h > p.n * gq / (1 - gq)
            assert run.status == "Factored"


# Verifies: NUM-025
def test_tridiagonal_eigenvalues_equal_the_closed_form() -> None:
    p = next(q for q in probs.eig_problems(small=True) if "TRIDIAG121" in q.name)
    er = ref.eig_reference(p, PREC, CHECK, DIGITS)
    with mp.workprec(PREC):
        closed = [2 - 2 * mp.cos(j * mp.pi / (p.n + 1)) for j in range(1, p.n + 1)]
        assert er.values == [ref.fmt(v, DIGITS) for v in closed]
    for prec in BOTH:
        run = model.jacobi(prec, p.a, p.n)
        assert run.status == "Converged"
        with mp.workprec(PREC):
            assert all(abs(mpf(a) - b) <= 2 * p.n * run.sweeps * mpf(2) ** -50
                       for a, b in zip(run.values, closed, strict=True))  # fmt: skip


# Verifies: NUM-025
def test_hilbert_eigenproblems_are_rounded_once_and_spd() -> None:
    """The Hilbert eigenproblems (issue #38): entries RN(1/(i + j + 1)), positive definite.

    Independent of the oracle's eigen-solver: the product of the reference eigenvalues equals the
    exact rational determinant of the rounded matrix, and their sum its trace.
    """
    hil = [q for q in probs.eig_problems(small=True) if "-HILBERT-" in q.name]
    assert sorted(q.precision for q in hil) == sorted(BOTH)
    for p in hil:
        n = p.n
        rows = [[probs.dd_value(p.a[j * n + i]) for j in range(n)] for i in range(n)]
        for i, j in itertools.product(range(n), range(n)):
            exact = Fraction(1, i + j + 1)
            hi = float(exact)
            want = (hi, float(exact - Fraction(hi)) if p.precision == "DD" else 0.0)
            assert p.a[j * n + i] == want
        pivots, breakdown = probs.exact_ldl(p)
        assert breakdown == 0
        er = ref.eig_reference(p, PREC, CHECK, DIGITS)
        assert mp.isfinite(er.kappa_a0)
        with mp.workprec(PREC):
            vals = [mpf(v) for v in er.values]
            det = math.prod(pivots, start=Fraction(1))
            assert abs(mp.fprod(vals) / (mpf(det.numerator) / det.denominator) - 1) <= mpf(10) ** (
                -DIGITS + 5
            )
            trace = sum((rows[i][i] for i in range(n)), Fraction(0))
            assert abs(mp.fsum(vals) - mpf(trace.numerator) / trace.denominator) <= mpf(10) ** (
                -DIGITS + 5
            )
        run = model.jacobi(p.precision, p.a, n)
        assert run.status == "Converged"


def _hilbert_f64(n: int) -> probs.MatrixProblem:
    """The binary64 Hilbert matrix RN(1/(i + j + 1)), 0-based, built here from its definition."""
    a = tuple(probs.round_to(Fraction(1, i + j + 1), "F64") for j in range(n) for i in range(n))
    return probs.MatrixProblem(f"HILBERT-N{n}", "EIG", "F64", n, a)


# Verifies: NUM-025
def test_every_hilbert_eigenproblem_is_rounded_once_and_spd_and_the_boundary() -> None:
    """All registered Hilbert sizes (not only the pytest subset) by exact rational LDL^T.

    Every registered problem, both precisions, has the entries RN(1/(i + j + 1)) and positive
    pivots. The problems are exactly the runs pre-registered in tests/vectors/least-squares.toml
    (an expectation independent of EIG_HILBERT_N, from which eig_problems builds them). ADR-0011's
    boundary: the binary64 matrix one size above the largest registered (n = 13) is still
    positive definite, and two sizes above (n = 14) is indefinite.
    """
    hil = [q for q in probs.eig_problems() if "-HILBERT-" in q.name]
    vectors = tomllib.loads(lsq_vectors.VECTOR_FILE.read_text(encoding="utf-8"))["vector"]
    status = re.compile(r"^LSQ-(?P<prec>F64|DD)-EIG-HILBERT-N(?P<n>\d+)-STATUS$")
    registered = {
        (m["prec"], int(m["n"])) for v in vectors if (m := status.match(str(v["id"])))
    }  # fmt: skip
    assert registered, "no Hilbert run in least-squares.toml"
    assert {p for p, _ in registered} == set(BOTH)
    assert sorted((q.precision, q.n) for q in hil) == sorted(registered)
    for p in hil:
        n = p.n
        for i, j in itertools.product(range(n), range(n)):
            exact = Fraction(1, i + j + 1)
            hi = float(exact)
            want = (hi, float(exact - Fraction(hi)) if p.precision == "DD" else 0.0)
            assert p.a[j * n + i] == want, p.name
        pivots, breakdown = probs.exact_ldl(p)
        assert breakdown == 0, p.name
        assert all(d > 0 for d in pivots), p.name
    top = max(n for _, n in registered)
    assert probs.exact_ldl(_hilbert_f64(top + 1))[1] == 0
    assert probs.exact_ldl(_hilbert_f64(top + 2))[1] != 0


# Verifies: NUM-025
def test_jacobi_edge_cases() -> None:
    diag = next(q for q in probs.eig_problems(small=True) if "-DIAG-" in q.name)
    run = model.jacobi("F64", diag.a, diag.n)
    assert (run.status, run.rotations, run.sweeps) == ("Converged", 0, 1)
    big = model.EIGEN_MAX_N + 1
    assert model.jacobi("F64", [(1.0, 0.0)] * big * big, big).status == "DimensionTooLarge"
    capped = next(q for q in probs.eig_problems(small=True) if "WILKINSON" in q.name)
    assert model.jacobi("F64", capped.a, capped.n, max_sweeps=1).status == "SweepLimit"


# Verifies: NUM-021
def test_ar1_cholesky_factor_has_its_closed_form_and_notpd_breaks_at_its_column() -> None:
    m = probs.GLS_M
    exact_v = probs.ar1("0.5", m, "F64")  # rho = 1/2: every entry exact
    p = probs.LsqProblem("v", "GLS", "F64", m, 1, (), (), cov=exact_v)
    sp_low = None
    with mp.workprec(PREC):
        vm = mp.matrix(m, m)
        for j in range(m):
            for i in range(m):
                vm[i, j] = mpf(probs.dd_value(p.cov[j * m + i]))  # type: ignore[index]
        sp_low = mp.cholesky(vm)
        rho = mpf(1) / 2
        for i in range(m):
            for j in range(i + 1):
                closed = rho**i if j == 0 else rho ** (i - j) * mp.sqrt(1 - rho**2)
                assert abs(sp_low[i, j] - closed) <= mpf(2) ** (-PREC + 8)
    notpd = next(q for q in probs.gls_problems() if q.name == "GLS-NOTPD-F64")
    assert notpd.cov is not None
    mat = probs.MatrixProblem("V", "GLS", "F64", m, notpd.cov)
    assert probs.exact_ldl(mat)[1] == probs.GLS_NOTPD_COLUMN
    run = model.solve_lsq("F64", notpd.m, notpd.n, notpd.a, notpd.b, cov=notpd.cov)
    assert (run.status, run.v_breakdown_column) == (
        "CovarianceNotPositiveDefinite",
        probs.GLS_NOTPD_COLUMN,
    )


# Verifies: NUM-021
def test_trendharm_entries_clear_the_rounding_boundaries() -> None:
    _, bad = probs.trendharm_design(64)
    assert bad == []
    mid = (Fraction(1) + Fraction(math.nextafter(1.0, 2.0))) / 2
    assert probs.boundary_margin(mid) == 0
    assert probs.dd_trig_bound() > 0


# --- NIST StRD ----------------------------------------------------------------------------


# Verifies: TST-006, NUM-021
def test_nist_pins_match_the_adr() -> None:
    adr = ADR.read_text(encoding="utf-8")
    for name in ("Longley", "Filip"):
        assert lsq_nist.BY_NAME[name].sha256 in adr
    assert len(lsq_nist.DATASETS) == 11
    assert all(re.fullmatch(r"[0-9a-f]{64}", ds.sha256) for ds in lsq_nist.DATASETS)


# Verifies: TST-006
def test_every_committed_nist_file_matches_its_pin() -> None:
    files = sorted(p.name for p in lsq_nist.DATA_DIR.glob("*.dat"))
    assert files == sorted(f"{ds.name}.dat" for ds in lsq_nist.DATASETS)
    for ds in lsq_nist.DATASETS:
        assert hashlib.sha256(lsq_nist.load(ds)).hexdigest() == ds.sha256


# Verifies: TST-006, NUM-021
def test_every_nist_certificate_holds(nist_texts: dict[str, str]) -> None:
    for ds in lsq_nist.DATASETS:
        chk = lsq_nist.certificate_check(ds, nist_texts[ds.name])
        assert chk.failures == [], chk.failures
        assert chk.qr_digits_agree


# Verifies: TST-006
def test_nist_load_rejects_a_wrong_hash(tmp_path: Path) -> None:
    ds = lsq_nist.BY_NAME["NoInt2"]
    (tmp_path / "NoInt2.dat").write_bytes(b"not the data set")
    with pytest.raises(lsq_nist.NistError):
        lsq_nist.load(ds, tmp_path)


# Verifies: NUM-021
def test_nist_certificate_check_catches_a_wrong_value(nist_texts: dict[str, str]) -> None:
    ds = lsq_nist.BY_NAME["Norris"]
    text = nist_texts["Norris"].replace("-0.262323073774029", "-0.262323073774028", 1)
    assert lsq_nist.certificate_check(ds, text).failures != []


def _adr_figure(pattern: str) -> Fraction:
    """A figure a.b·10⁻ᵏ of ADR-0011 matched by ``pattern`` (one group: the figure)."""
    m = re.search(pattern, ADR.read_text(encoding="utf-8"), re.DOTALL)
    assert m is not None
    mant, exp = m.group(1).split("·10")
    sup = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
    return Fraction(mant) * Fraction(10) ** int(exp.translate(sup))


# Verifies: NUM-021
def test_nist_data_rounding_shifts_match_the_adr(nist_texts: dict[str, str]) -> None:
    figures = {
        "Filip": _adr_figure(r"largest relative coefficient shift is (\S+·10\S+);"),
        "Wampler2": _adr_figure(r"for Wampler2,\s+(\S+·10\S+);"),
        "Longley": _adr_figure(r"for Longley, (\S+·10\S+)\)"),
    }
    for name, figure in figures.items():
        ds = lsq_nist.BY_NAME[name]
        chk = lsq_nist.certificate_check(ds, nist_texts[name])
        p = lsq_nist.rounded_problem(ds, nist_texts[name], "F64")
        route, _ = ref.qr_route(p, CHECK)
        shift = lsq_nist.rounding_shift(chk.exact.x, route.x)
        assert Fraction(mp.nstr(shift, 2)) == figure, name


# --- Appendix A ---------------------------------------------------------------------------


# Verifies: NUM-021
def test_appendix_a_observed_errors_stay_below_their_bounds() -> None:
    _, worst = lsq_appendix.run(quick=True)
    assert set(worst) == set(lsq_appendix.RATIOS)
    assert all(v < 1 for v in worst.values()), worst
    # the quick-set figure ADR-0011 quotes
    assert (
        lsq_figures.findings(lsq_figures.appendix_values(worst, quick=True), require_all=False)
        == []
    )


# --- the tables ---------------------------------------------------------------------------


# Verifies: TST-006
def test_lsq_tables_are_listed_and_reject_sampling_options() -> None:
    assert set(lsq_tables.FAMILY_TABLES) <= set(golden.TABLES)
    for table in lsq_tables.FAMILY_TABLES:
        with pytest.raises(golden.GoldenError):
            golden.Params(table, rows=8).validate()
    out = subprocess.run(
        [sys.executable, "-m", "vectors_gen", "list"], cwd=TOOLS, check=True,
        capture_output=True, text=True,
    ).stdout  # fmt: skip
    assert all(t in out for t in lsq_tables.FAMILY_TABLES)


# Verifies: TST-006, NUM-022
def test_rankdef_table_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    table = "lsq_rankdef"
    text = golden.generate(golden.Params(table))
    assert text == golden.generate(golden.Params(table))
    out = tmp_path / f"{table}.csv"
    cmd = [sys.executable, "-m", "vectors_gen", "generate", table, "--out", str(out)]
    subprocess.run(cmd, cwd=TOOLS, check=True)  # noqa: S603
    assert out.read_bytes() == text.encode("utf-8")
    assert golden.params_from_table(text) == golden.Params(table)
    assert golden.check_table(out) == []
    assert "rank_exact" in text
    out.write_bytes(text.replace(",rank_exact,,,,,4", ",rank_exact,,,,,5", 1).encode("utf-8"))
    assert golden.check_table(out) != []


# Verifies: TST-006, NUM-021, NUM-023, NUM-024, NUM-025
@pytest.mark.parametrize("table", ["lsq_well", "lsq_graded", "lsq_kahan", "lsq_gls", "lsq_chol",
                                   "lsq_eig", "lsq_nist"])  # fmt: skip
def test_small_tables_are_deterministic_with_agreeing_references(table: str) -> None:
    first = golden.generate_lsq(golden.Params(table), small=True)
    assert first == golden.generate_lsq(golden.Params(table), small=True)
    header = [ln for ln in first.splitlines() if ln.startswith("#")]
    assert any(ln.startswith("# command: ") for ln in header)
    assert any(ln.startswith("# problem: ") for ln in header)
    rows = [ln.split(",") for ln in first.splitlines() if not ln.startswith("#")][1:]
    assert all(len(r) == len(lsq_tables.COLUMNS.split(",")) for r in rows)
    quantities = {r[1] for r in rows}
    assert {"A", "x"} <= quantities or {"A", "value"} <= quantities


# Verifies: NUM-021
def test_equilibration_of_the_column_of_ones_agrees_in_both_models() -> None:
    p = probs.trendharm_problems((512,))[0]  # ||1|| = sqrt(512) = 2^4.5, the draft rule's tie
    sp = ref.scaled_problem(p, PREC)
    for prec in BOTH:
        run = model.solve_lsq(prec, p.m, p.n, p.a, p.b, covariance=False)
        assert run.exponents == sp.exps, prec
    ones = probs.LsqProblem("ones", "", "F64", 16, 1, ((1.0, 0.0),) * 16, ((1.0, 0.0),) * 16)
    assert ref.scaled_problem(ones, PREC).exps == [2]  # norm 4: scaled norm 1


# --- the rules the model pins (each test fails under the named mutant) -------------------------


# Verifies: NUM-022
def test_pivot_ties_go_to_the_lowest_index_on_rankdef_dup() -> None:
    # column 4 duplicates column 2: when both are largest, the lowest index (column 2) is taken;
    # taking the highest index instead gives the order [4, 3, 0, 2, 1]
    p = next(q for q in probs.rankdef_problems() if "-DUP-" in q.name)
    for prec in BOTH:
        assert model.solve_lsq(prec, p.m, p.n, p.a, p.b).pivots == [4, 1, 0, 2, 3]


# Verifies: NUM-022
def test_rank_tolerance_uses_max_of_m_and_n() -> None:
    # last pivot ratio about 12 EPSILON: below max(m, n) EPSILON = 20 EPSILON (rank n - 1), above
    # min(m, n) EPSILON = 5 EPSILON (rank n); the construction of NEARRANK, delta = 2^-48
    m, n = 20, 5
    base, signs, b = probs.nearrank_parts("RANKTOL-20X5", m, n)
    a = probs.nearrank_design("RANKTOL", base, signs, Fraction(1, 2**48), "F64")
    eps = Fraction(2) ** model.EPS_LOG2["F64"]
    exact_ratio = model.solve_lsq("F64", m, n, a, b, rank_tol=Fraction(0))
    rr = Fraction(abs(exact_ratio.r_factor[n - 1][n - 1])) / Fraction(
        abs(exact_ratio.r_factor[0][0])
    )
    assert min(m, n) * eps < rr <= max(m, n) * eps
    default = model.solve_lsq("F64", m, n, a, b)
    assert (default.rank, default.status, default.rank_tol) == (
        n - 1,
        "RankDeficient",
        max(m, n) * eps,
    )
    assert model.solve_lsq("F64", m, n, a, b, rank_tol=min(m, n) * eps).rank == n


# Verifies: NUM-022
def test_highams_alternative_vector_raises_the_estimate() -> None:
    # a 4 x 4 triangular matrix (seeded) on which Hager's iteration stops low and Higham's
    # alternative vector x_i = (-1)^(i+1) (1 + (i - 1)/(k - 1)) gives the larger estimate
    k = 4
    rng = make_rng(49)
    r = [[uniform(rng, -1.0, 1.0) for _ in range(j + 1)] for j in range(k)]
    for j in range(k):
        r[j][j] += 1 / 5 if r[j][j] > 0 else -1 / 5
    ar = model.F64()

    def solve(x: Sequence[float]) -> list[float]:
        return model.back_substitute(ar, r, x, k)

    def solve_t(x: Sequence[float]) -> list[float]:
        return model.forward_substitute_transpose(ar, r, x, k)

    est = model.hager_estimate(ar, k, solve, solve_t)
    alt = [(1 + i / (k - 1)) * (-1) ** i for i in range(k)]
    est2 = 2 * sum(abs(v) for v in solve(alt)) / (3 * k)
    norm1_inv = max(sum(abs(v) for v in solve([float(i == j) for i in range(k)])) for j in range(k))
    assert est.value == est2
    assert est2 <= norm1_inv  # a lower estimate of ||R^-1||_1 (the largest column sum)
    first = solve([1 / k] * k)
    assert est2 > sum(abs(v) for v in first)


# Verifies: TST-006, NUM-021
def test_adr_figures_match_the_generator() -> None:
    # N_T, epsilon_T, Filip, the shifts, GLS and KAHAN; the Appendix A full-set ratios and the
    # -OPS margins are checked by `vectors_gen lsq-verify` (the CI job), the quick set above
    computed = lsq_figures.cheap_values()
    assert lsq_figures.findings(computed, require_all=False) == []
    stated = lsq_figures.stated()
    full_only = {k for k in stated if k.startswith(("appendix ", "ops "))}
    assert set(stated) - full_only <= set(computed)
    for m, n in lsq_figures.SIZES:
        assert int(stated[f"N_T m={m} n={n}"]) == model.n_total(m, n)


# Verifies: TST-006
def test_adr_figure_check_catches_a_drift() -> None:
    text = lsq_figures.ADR.read_text(encoding="utf-8").replace(
        "Filip F64 W_x = 3.2e-2", "Filip F64 W_x = 3.5e-2"
    )
    found = lsq_figures.findings({"Filip F64 W_x": mpf(3) / 100}, require_all=False, text=text)
    assert len(found) == 1
    assert (
        lsq_figures.findings({"Filip F64 W_x": mpf(35) / 1000}, require_all=False, text=text) == []
    )
    assert lsq_figures.findings({}, require_all=True, text=text) != []
