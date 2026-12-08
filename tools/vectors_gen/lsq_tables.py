# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ADR-0011 golden tables, the calibration-model report and the figures (ROADMAP 7.1).

Ten tables, one per family: ``lsq_well``, ``lsq_graded``, ``lsq_nearrank``, ``lsq_rankdef``,
``lsq_kahan``, ``lsq_trendharm``, ``lsq_nist``, ``lsq_gls``, ``lsq_chol`` and ``lsq_eig``. **None is
committed in sub-step 7.1** (TST-006: the generator lands first; the tables come with 7.2). Format
``ferro-fidelity-golden-csv/1`` with the provenance header of every golden table, one
``# problem:`` line per problem, and the columns

    problem,quantity,i,j,hi,lo,reference

(indices 0-based; inputs in ``hi, lo`` as exact double words in ``float.hex()``, ``lo = 0`` for
binary64 data; references in ``reference``: 45 significant digits, an integer, or a NIST
certificate string verbatim). Quantities:

* inputs: ``A`` (i, j), ``b`` (i), ``w`` (i), ``V`` (i <= j: the upper triangle the solver reads);
* least-squares references (full rank only): ``x`` (j), ``r`` (i: the weighted or whitened
  residual of the rows used, by original row index), ``C`` ((A^T W A)^-1, i <= j), ``e`` (j: the
  equilibration exponent, column j scaled by 2^-e_j), ``e_tie`` (j: a column whose norm is at a
  tie 2^(e_j - 1/2), so that a solver's rounding may choose the exponent given instead),
  ``kappa2``, ``norm_As``, ``norm_xs``, ``norm_b``, ``norm_r``, ``rank_exact`` (integer data),
  ``kappa2_V``, ``cond2_RVT``,
  ``breakdown_V`` (j = 0: the 1-based column; j = 1: the exact pivot), ``sd`` (j) and
  ``residual_sd`` (NIST);
* NIST, exact decimal data: ``cert_estimate``, ``cert_sd`` (j), ``cert_residual_sd``,
  ``cert_r_squared`` (NIST's strings), ``exact_x``, ``exact_sd`` (j), ``exact_residual_sd``,
  ``exact_r_squared``; per rounded problem ``shift`` (the largest relative coefficient shift) and
  ``delta_x``, ``delta_sd`` (j), ``delta_residual_sd`` (rounded minus exact);
* Cholesky: ``R`` (i <= j), ``x`` (the solution of A x = b), ``breakdown`` (as ``breakdown_V``),
  ``kappa2_H``, ``lambda_min_H``, ``kappa1``;
* eigen: ``value`` (i, ascending), ``vector`` (i = eigenvalue, j = component), ``kappa_A0``,
  ``norm2``.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import mpmath
from mpmath import mp, mpf

from vectors_gen import lsq_model as model
from vectors_gen import lsq_nist as nist
from vectors_gen import lsq_problems as probs
from vectors_gen import lsq_reference as ref
from vectors_gen.lsq_problems import LsqProblem, MatrixProblem, dd_value

Num = Any
Run = model.LsqRun | model.CholeskyRun | model.EigenRun
FAMILY_TABLES = (
    "lsq_well", "lsq_graded", "lsq_nearrank", "lsq_rankdef", "lsq_kahan", "lsq_trendharm",
    "lsq_nist", "lsq_gls", "lsq_chol", "lsq_eig",
)  # fmt: skip
DESCRIPTION = {
    "lsq_well": "WELL: A = U diag(sigma) V^T, sigma geometric (kappa_2(A) = 1e1..1e20), "
    "consistent and inconsistent data",
    "lsq_graded": "GRADED: WELL with columns scaled by 2^(-40..40) and with stiff weights "
    "10^(12..-12), sorted and reversed rows",
    "lsq_nearrank": "NEARRANK: sigma_min/sigma_max(A_s) near 10 tau_r and tau_r/10",
    "lsq_rankdef": "RANKDEF: integer designs with an exact dependency, and m_used < n",
    "lsq_kahan": "KAHAN: Kahan's matrix, n = 30, every pivot above tau_r, sigma_min below it",
    "lsq_trendharm": "TRENDHARM: 1, t, t^2, sin and cos of 14 frequencies, n = 31, "
    "m = 512 and 12 500",
    "lsq_nist": "NIST StRD linear regression data sets (rounded data and exact decimal data)",
    "lsq_gls": "GLS: m = 64, n = 4, AR(1) observation covariances and a non-positive-definite V",
    "lsq_chol": "CHOL: Pascal, Hilbert, WELL-type SPD, Theorem 10.7's boundary, breakdowns",
    "lsq_eig": "EIG: graded SPD, 1-2-1, W21+, I + u u^T, indefinite, diagonal, n = 1, 2",
}


class TableError(RuntimeError):
    """A table cannot be generated."""


def _nist_problems(*, small: bool) -> list[LsqProblem]:
    names = ("Norris", "NoInt1", "Wampler1") if small else [d.name for d in nist.DATASETS]
    out = []
    for name in names:
        ds = nist.BY_NAME[name]
        text = nist.fetch(ds).decode("utf-8")
        out += [nist.rounded_problem(ds, text, prec) for prec in ("F64", "DD")]
    return out


def lsq_problems(table: str, *, small: bool = False) -> list[LsqProblem]:
    """Return the least-squares problems of a table (``small``: the pytest subset)."""
    builders: dict[str, Callable[[], list[LsqProblem]]] = {
        "lsq_well": lambda: probs.well_problems(((20, 5),) if small else probs.WELL_SIZES),
        "lsq_graded": lambda: probs.graded_problems(((20, 5),) if small else probs.GRADED_SIZES),
        "lsq_nearrank": lambda: probs.nearrank_problems(
            ((20, 5),) if small else probs.NEARRANK_SIZES
        ),
        "lsq_rankdef": probs.rankdef_problems,
        "lsq_kahan": probs.kahan_problems,
        "lsq_trendharm": lambda: probs.trendharm_problems((512,) if small else probs.TRENDHARM_M),
        "lsq_nist": lambda: _nist_problems(small=small),
        "lsq_gls": lambda: probs.gls_problems(small=small),
    }
    return builders[table]() if table in builders else []


def matrix_problems(table: str, *, small: bool = False) -> list[MatrixProblem]:
    """Return the Cholesky or eigen problems of a table."""
    if table == "lsq_chol":
        return probs.chol_problems(small=small)
    if table == "lsq_eig":
        return probs.eig_problems(small=small)
    return []


class _Writer:
    def __init__(self) -> None:
        self.out = io.StringIO()

    def line(  # noqa: PLR0913 - the columns of a row
        self,
        problem: str,
        qty: str,
        i: int | str = "",
        j: int | str = "",
        *,
        dd: tuple[float, float] | None = None,
        value: str = "",
    ) -> None:
        hi, lo = ("", "") if dd is None else (dd[0].hex(), dd[1].hex())
        self.out.write(f"{problem},{qty},{i},{j},{hi},{lo},{value}\n")


def _write_lsq_inputs(w: _Writer, p: LsqProblem) -> None:
    for j in range(p.n):
        for i in range(p.m):
            w.line(p.name, "A", i, j, dd=p.a[j * p.m + i])
    for i, v in enumerate(p.b):
        w.line(p.name, "b", i, "", dd=v)
    if p.weights is not None:
        for i, v in enumerate(p.weights):
            w.line(p.name, "w", i, "", dd=v)
    if p.cov is not None:
        for j in range(p.m):
            for i in range(j + 1):
                w.line(p.name, "V", i, j, dd=p.cov[j * p.m + i])


def _full_rank(p: LsqProblem) -> bool:
    return p.family not in ("RANKDEF",) and not (p.cov is not None and "NOTPD" in p.name)


def _write_lsq_refs(w: _Writer, p: LsqProblem, prec: int, check: int, digits: int) -> None:
    if p.integer:
        rows = [i for i in range(p.m) if p.weights is None or dd_value(p.weights[i]) > 0]
        cols = [[dd_value(p.a[j * p.m + i]) for i in rows] for j in range(p.n)]
        w.line(p.name, "rank_exact", value=str(probs.exact_rank(cols)))
    if p.cov is not None and "NOTPD" in p.name:
        vm = MatrixProblem(p.name, "GLS", p.precision, p.m, p.cov)
        ds, col = probs.exact_ldl(vm)
        w.line(p.name, "breakdown_V", "", 0, value=str(col))
        with mp.workprec(prec):
            piv = ds[col - 1]
            w.line(
                p.name,
                "breakdown_V",
                "",
                1,
                value=ref.fmt(mpf(piv.numerator) / piv.denominator, digits),
            )
    if not _full_rank(p):
        return
    r = ref.lsq_reference(p, prec, check, digits)
    for j, v in enumerate(r.x):
        w.line(p.name, "x", "", j, value=v)
    for i, v in zip(r.rows, r.r, strict=True):
        w.line(p.name, "r", i, "", value=v)
    for i in range(p.n):
        for j in range(i, p.n):
            w.line(p.name, "C", i, j, value=r.cov[i * p.n + j])
    for j, e in enumerate(r.exps):
        w.line(p.name, "e", "", j, value=str(e))
    for j in r.ties:  # the norm is at a tie: a solver may use e_j - 1 (as rounding decides)
        w.line(p.name, "e_tie", "", j, value=str(r.exps[j] - 1))
    for k, v in r.scalars.items():
        w.line(p.name, k, value=v)


def _write_nist_extra(w: _Writer, prec: int, digits: int, *, small: bool) -> list[str]:
    names = ("Norris", "NoInt1", "Wampler1") if small else [d.name for d in nist.DATASETS]
    failures = []
    for name in names:
        ds = nist.BY_NAME[name]
        text = nist.fetch(ds).decode("utf-8")
        chk = nist.certificate_check(ds, text)
        failures += chk.failures
        parsed = nist.parse(text)
        label = f"NIST-{name.upper()}-EXACT"
        for j, text_v in enumerate(parsed.estimates):
            w.line(label, "cert_estimate", "", j, value=text_v)
        for j, text_v in enumerate(parsed.sds):
            w.line(label, "cert_sd", "", j, value=text_v)
        w.line(label, "cert_residual_sd", value=parsed.residual_sd)
        w.line(label, "cert_r_squared", value=parsed.r_squared)
        with mp.workprec(prec):
            for j, q in enumerate(chk.exact.x):
                w.line(label, "exact_x", "", j, value=ref.fmt(_q(q), digits))
            for j, v in enumerate(chk.sd):
                w.line(label, "exact_sd", "", j, value=_fmt0(v, digits))
            w.line(label, "exact_residual_sd", value=_fmt0(chk.residual_sd, digits))
            w.line(label, "exact_r_squared", value=ref.fmt(_q(chk.exact.r_squared), digits))
    return failures


def _q(v: Fraction) -> Num:
    return mpf(v.numerator) / v.denominator


def _fmt0(v: Num, digits: int) -> str:
    return "0" if v == 0 else ref.fmt(v, digits)


def _write_nist_rounded_extra(w: _Writer, p: LsqProblem, prec: int, digits: int) -> None:
    """sd, residual sd, the shift and the differences from the exact-data reference."""
    name = p.name.split("-")[1]
    ds = next(d for d in nist.DATASETS if d.name.upper() == name)
    text = nist.fetch(ds).decode("utf-8")
    chk = nist.certificate_check(ds, text)
    route, _ = ref.qr_route(p, max(prec, 384))
    with mp.workprec(max(prec, 384)):
        dof = p.m - p.n
        nr2 = mp.fsum(v * v for v in route.r)
        nb2 = mp.fsum(_q(dd_value(v)) ** 2 for v in p.b)
        # a residual below 10^-digits ||b|| is a zero residual (Wampler1: an exact fit)
        exact_fit = nr2 <= nb2 * mpf(10) ** (-2 * digits)
        s = mp.sqrt(nr2 / dof) if dof and not exact_fit else mpf(0)
        sd = [s * mp.sqrt(route.cov[j][j]) for j in range(p.n)]
        for j, v in enumerate(sd):
            w.line(p.name, "sd", "", j, value=_fmt0(v, digits))
        w.line(p.name, "residual_sd", value=_fmt0(s, digits))
        w.line(p.name, "shift", value=ref.fmt(nist.rounding_shift(chk.exact.x, route.x), digits))
        for j, v in enumerate(route.x):
            w.line(p.name, "delta_x", "", j, value=_fmt0(v - _q(chk.exact.x[j]), digits))
        for j, v in enumerate(sd):
            w.line(p.name, "delta_sd", "", j, value=_fmt0(v - chk.sd[j], digits))
        w.line(p.name, "delta_residual_sd", value=_fmt0(s - chk.residual_sd, digits))


def _write_matrix(w: _Writer, p: MatrixProblem, prec: int, check: int, digits: int) -> None:
    n = p.n
    for j in range(n):
        for i in range(j + 1):
            w.line(p.name, "A", i, j, dd=p.a[j * n + i])
    for i, bv in enumerate(p.b):
        w.line(p.name, "b", i, "", dd=bv)
    if p.family == "CHOL":
        _write_chol(w, p, prec, check, digits)
    else:
        _write_eig(w, p, prec, check, digits)


def _write_chol(w: _Writer, p: MatrixProblem, prec: int, check: int, digits: int) -> None:
    n = p.n
    cr = ref.chol_reference(p, prec, check, digits)
    if cr.breakdown:
        w.line(p.name, "breakdown", "", 0, value=str(cr.breakdown))
        with mp.workprec(prec):
            w.line(p.name, "breakdown", "", 1, value=_fmt0(_q(cr.pivots[-1]), digits))
    else:
        k = 0
        for j in range(n):
            for i in range(j + 1):
                w.line(p.name, "R", i, j, value=cr.r[k])
                k += 1
        for i, v in enumerate(cr.x):
            w.line(p.name, "x", i, value=v)
        with mp.workprec(prec):
            w.line(p.name, "kappa1", value=ref.fmt(_q(cr.kappa1 or Fraction(0)), digits))
    if mp.isfinite(cr.kappa2_h):
        w.line(p.name, "kappa2_H", value=ref.fmt(cr.kappa2_h, digits))
    if mp.isfinite(cr.lambda_min_h):
        w.line(p.name, "lambda_min_H", value=_fmt0(cr.lambda_min_h, digits))
    if "THM107" in p.name:
        g = model.gamma(n + 1, "F64" if p.precision == "F64" else "DD")
        with mp.workprec(prec):
            if not cr.lambda_min_h > n * _q(g) / (1 - _q(g)):
                msg = f"{p.name}: lambda_min(H) is not inside Theorem 10.7's condition"
                raise TableError(msg)


def _write_eig(w: _Writer, p: MatrixProblem, prec: int, check: int, digits: int) -> None:
    er = ref.eig_reference(p, prec, check, digits)
    for i, v in enumerate(er.values):
        w.line(p.name, "value", i, value=v)
    for i, vec in sorted(er.vectors.items()):
        for j, v in enumerate(vec):
            w.line(p.name, "vector", i, j, value=v)
    if mp.isfinite(er.kappa_a0):
        w.line(p.name, "kappa_A0", value=ref.fmt(er.kappa_a0, digits))
    w.line(p.name, "norm2", value=_fmt0(er.norm2, digits))


@dataclass(frozen=True)
class TableSpec:
    """What a table's header records."""

    table: str
    prec: int
    check_prec: int
    digits: int


def problem_lines(table: str, *, small: bool = False) -> list[str]:
    """One header line per problem: name, precision, size, note."""
    out = []
    for p in lsq_problems(table, small=small):
        weights = ", diagonal weights" if p.weights is not None else ""
        cov = ", covariance V" if p.cov is not None else ""
        out.append(f"# problem: {p.name}; {p.precision}; {p.m} x {p.n}{weights}{cov}; {p.note}")
    for q in matrix_problems(table, small=small):
        out.append(f"# problem: {q.name}; {q.precision}; {q.n} x {q.n}; {q.note}")
    return out


def table_body(spec: TableSpec, *, small: bool = False) -> tuple[list[str], str]:
    """Return the ``# problem:`` lines and the data rows of a table."""
    if spec.table not in FAMILY_TABLES:
        msg = f"unknown least-squares table {spec.table!r}"
        raise TableError(msg)
    w = _Writer()
    try:
        failures: list[str] = []
        for p in lsq_problems(spec.table, small=small):
            _write_lsq_inputs(w, p)
            _write_lsq_refs(w, p, spec.prec, spec.check_prec, spec.digits)
            if p.family == "NIST":
                _write_nist_rounded_extra(w, p, spec.prec, spec.digits)
        if spec.table == "lsq_nist":
            failures += _write_nist_extra(w, spec.prec, spec.digits, small=small)
        for q in matrix_problems(spec.table, small=small):
            _write_matrix(w, q, spec.prec, spec.check_prec, spec.digits)
    except (ref.ReferenceError, probs.ProblemError, nist.NistError) as exc:
        raise TableError(str(exc)) from exc
    if failures:
        raise TableError("; ".join(failures))
    return problem_lines(spec.table, small=small), w.out.getvalue()


def header_lines(spec: TableSpec) -> list[str]:
    """Return the table-specific header lines (after the common start)."""
    return [
        f"# table: {spec.table}",
        f"# family: {DESCRIPTION[spec.table]}",
        "# definition: ADR-0011 (docs/adr/0011-least-squares.md), Evidence; ROADMAP 7.1",
        "# reference: least squares by mpmath qr at the working and check precisions and by the "
        f"normal equations at {max(ref.NORMAL_PREC, 2 * spec.check_prec)} bits (all equal to the "
        "digits); eigsy and svd_r at both precisions; exact rational ranks and Cholesky pivots",
        "# references are for the rounded data the solver receives; NIST certificate rows "
        "(cert_*, exact_*) for the exact decimal data",
        f"# tool: mpmath {mpmath.__version__} (BSD-3-Clause), backend {mpmath.libmp.BACKEND}",
        f"# working_precision_bits: {spec.prec}",
        f"# check_precision_bits: {spec.check_prec}",
        f"# digits: {spec.digits} significant, rounded to nearest (mpmath.nstr)",
        "# inputs: exact double words hi, lo in float.hex() (lo = 0 for binary64 data); "
        "indices 0-based; matrices column-major",
        f"# seed: {probs.LSQ_SEED} (per construction: first 8 bytes of "
        f'SHA-256("{probs.LSQ_SEED}:<construction name>"))',
    ]


COLUMNS = "problem,quantity,i,j,hi,lo,reference"


# ------------------------------------------------------------------------ model report
@dataclass(frozen=True)
class Registered:
    """A registered calibration run: a problem in one precision."""

    run_id: str
    precision: str
    problem: LsqProblem | MatrixProblem


def registered_runs(*, small: bool = False, families: Sequence[str] = FAMILY_TABLES) -> list[
        Registered]:  # fmt: skip
    """Every problem of every table in each precision it serves."""
    out = []
    for table in families:
        items: list[LsqProblem | MatrixProblem] = [
            *lsq_problems(table, small=small),
            *matrix_problems(table, small=small),
        ]
        for p in items:
            precs = ("F64", "DD") if p.precision == "BOTH" else (p.precision,)
            for prec in precs:
                base = p.name.removesuffix("-BOTH").removesuffix(f"-{prec}")
                out.append(Registered(f"LSQ-{prec}-{base}", prec, p))
    return out


def execute(reg: Registered) -> Run:
    """Run the calibration model on a registered problem."""
    p = reg.problem
    if isinstance(p, LsqProblem):
        return model.solve_lsq(reg.precision, p.m, p.n, p.a, p.b, weights=p.weights, cov=p.cov)
    if p.family == "CHOL":
        return model.cholesky(reg.precision, p.a, p.n)
    return model.jacobi(reg.precision, p.a, p.n)


#: The ``-BWD`` rows are registered for m <= 128 (ADR-0011); the model report follows.
BWD_MAX_M = 128


def backward_ratio(p: LsqProblem, run: model.LsqRun) -> tuple[Num, bool]:
    """Return (eta_F / ||[A_s, b]||_F / gamma_(N_T), whether the oracle's D equals the model's).

    The ``-BWD`` quantity of ADR-0011 for the model's solution of a full-rank problem; NaN when it
    does not apply (rank deficient, m > 128, or N_T u > 1/2).
    """
    sp = ref.scaled_problem(p, ref_prec := 256)
    same_d = not _d_differs(sp, run.exponents)
    if run.rank < p.n or len(sp.b) > BWD_MAX_M:
        return mp.nan, same_d
    with mp.workprec(ref_prec):
        y = [mpf(model.F64().to_fraction(v) if isinstance(v, float) else v) * mpf(2) ** e
             for v, e in zip(run.x, sp.exps, strict=True)]  # fmt: skip
        eta = ref.backward_error(sp.cols, sp.b, y)
        size = mp.sqrt(mp.fsum(v * v for c in sp.cols for v in c) + mp.fsum(v * v for v in sp.b))
        g = model.gamma(model.n_total(len(sp.b), p.n), run.precision)
        return eta / size / (mpf(g.numerator) / g.denominator), same_d


def format_run(reg: Registered, run: Run) -> str:
    """Return one line of the model report."""
    if isinstance(run, model.LsqRun):
        p = reg.problem
        bound = model.ops_bound(run.rows_used, p.n, run.ops_formula) if run.ops_formula else 0
        with mp.workprec(64):
            ratio = run.cond_estimate / run.kappa1_r if run.rank else mp.nan
            margin = run.cond_estimate * run.eps_t if run.rank else mp.nan
        bwd = "n/a"
        if isinstance(p, LsqProblem) and run.status != "CovarianceNotPositiveDefinite":
            value, same_d = backward_ratio(p, run)
            bwd = mp.nstr(value, 3) if mp.isfinite(value) else "n/a"
            bwd += "" if same_d else " (oracle D differs)"
        return (
            f"{reg.run_id}: status {run.status}; rank {run.rank}; estimator iterations "
            f"{run.estimator_iterations}; kappa1 estimate {mp.nstr(run.cond_estimate, 6)}; "
            f"ratio to kappa_1(R_s) {mp.nstr(ratio, 6)}; kappa1 est * eps_T {mp.nstr(margin, 4)}; "
            f"BWD in units of gamma_(N_T) {bwd}; "
            f"operations {run.ops} (F {float(run.ops_formula):.6g}, bound {float(bound):.6g}); "
            f"underflows {run.underflows}; overflows {run.overflows}"
        )
    if isinstance(run, model.CholeskyRun):
        return (
            f"{reg.run_id}: status {run.status}; column {run.column}; estimator iterations "
            f"{run.estimator_iterations}; kappa1 estimate {mp.nstr(run.cond_estimate, 6)}; "
            f"operations {run.ops}; underflows {run.underflows}; overflows {run.overflows}"
        )
    return (
        f"{reg.run_id}: status {run.status}; sweeps {run.sweeps}; rotations {run.rotations}; "
        f"off measure {mp.nstr(run.off_measure, 4)}; operations {run.ops}; "
        f"underflows {run.underflows}; overflows {run.overflows}"
    )


def underflow_findings(runs: Sequence[tuple[Registered, Run]]) -> list[str]:
    """Return the runs that break assumption (N) of Appendix A (an underflow or overflow)."""
    out = []
    for reg, run in runs:
        if run.underflows or run.overflows:
            out.append(f"{reg.run_id}: {run.underflows} underflows, {run.overflows} overflows")
    return out


def _d_differs(sp: ref.Scaled, exps: list[int]) -> bool:
    """Whether the model's exponents differ from the oracle's anywhere but at a tie column."""
    return any(
        a != b and not (j in sp.ties and a - 1 == b)
        for j, (a, b) in enumerate(zip(sp.exps, exps, strict=True))
    )


def equilibration_findings(runs: Sequence[tuple[Registered, Run]]) -> list[str]:
    """Return the least-squares runs whose equilibration differs from the oracle's D."""
    out = []
    for reg, run in runs:
        p = reg.problem
        if (
            isinstance(run, model.LsqRun)
            and isinstance(p, LsqProblem)
            and run.r_factor
            and _d_differs(ref.scaled_problem(p, 256), run.exponents)
        ):
            out.append(f"{reg.run_id}: the model's power-of-two scaling differs from D")
    return out


# ------------------------------------------------------------------------------ figures
def figures(*, small: bool = False) -> list[str]:
    """Recompute ADR-0011's stated figures (N_T, eps_T, Filip, GLS, NIST shifts)."""
    lines = []
    with mp.workprec(256):
        for m, n in ((512, 31), (8300, 31), (12500, 31), (82, 11), (64, 4)):
            big = model.n_total(m, n)
            for prec in model.PRECISIONS:
                e = model.eps_t(m, n, prec)
                g = model.gamma(big, prec)
                lines.append(
                    f"m = {m}, n = {n}, {prec}: N_T = {big}, N_T u = "
                    f"{mp.nstr(_q(big * model.UNIT_ROUNDOFF[prec]), 3)}, gamma = "
                    f"{mp.nstr(_q(g), 3)}, eps_T = {mp.nstr(e, 3)}, 1/(2 eps_T) = "
                    f"{mp.nstr(1 / (2 * e), 3)}"
                )
        for name in ("Filip",) if small else ("Filip", "Longley", "Wampler2"):
            ds = nist.BY_NAME[name]
            text = nist.fetch(ds).decode("utf-8")
            chk = nist.certificate_check(ds, text)
            for prec in model.PRECISIONS:
                p = nist.rounded_problem(ds, text, prec)
                r = ref.lsq_reference(p, 256, 384, 45)
                e = model.eps_t(p.m, p.n, prec)
                wx = ref.forward_unit(r.kappa2, e, r.norm_r, r.norm_as, r.norm_xs)
                route, _ = ref.qr_route(p, 384)
                shift = nist.rounding_shift(chk.exact.x, route.x)
                lines.append(
                    f"{p.name}: kappa_2(A_s) = {mp.nstr(r.kappa2, 3)}, N_T = "
                    f"{model.n_total(p.m, p.n)}, eps_T = {mp.nstr(e, 3)}, kappa_2 eps_T = "
                    f"{mp.nstr(r.kappa2 * e, 3)}, ||r|| = {mp.nstr(r.norm_r, 3)}, "
                    f"||A_s|| ||x_s|| = {mp.nstr(r.norm_as * r.norm_xs, 3)}, ||b|| = "
                    f"{mp.nstr(r.norm_b, 3)}, W_x = {mp.nstr(wx, 3)}, n kappa_2 eps_T = "
                    f"{mp.nstr(p.n * r.kappa2 * e, 3)}, shift from the exact data "
                    f"{mp.nstr(shift, 3)}"
                )
        for p in probs.gls_problems():
            if "NOTPD" in p.name or p.precision != "F64":
                continue
            t = ref.gls_terms(p)
            lines.append(
                f"{p.name}: kappa_2(V) = {mp.nstr(t['kappa2_V'], 3)}, cond_2(R_V^T) = "
                f"{mp.nstr(t['cond2_RVT'], 3)}, eps_T = {mp.nstr(model.eps_t(p.m, p.n, 'F64'), 3)}"
                f", eps_W = {mp.nstr(t['eps_W_F64'], 3)}, eps_G = {mp.nstr(t['eps_G_F64'], 3)}"
            )
    return lines
