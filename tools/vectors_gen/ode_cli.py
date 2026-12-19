# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``ode-*`` modes of ``python -m vectors_gen`` (ROADMAP 10.1; ADR-0012; TST-006).

* ``ode-tableaus [--out F]``: verify DOPRI5 exactly and refine and verify DOP853
  (:mod:`vectors_gen.ode_tableaus`); with ``--out``, write the coefficient table with its double
  words. Nothing it writes is committed in 10.1.
* ``ode-references [--only ID] [--out F]``: the references y(t_end) (and Phi, dy/dp, crossing
  times where closed) of the test problems at 256 and 384 bits (:mod:`vectors_gen.ode_problems`).
  The problems without a closed form use ``odefun`` and take minutes.
* ``ode-model [--only S] [--small]``: the calibration model (:mod:`vectors_gen.ode_model`), one
  line per run, plus the observed orders.
* ``ode-vectors [--out F] [--jobs N]``: the vector file ``tests/vectors/ode.toml`` of ROADMAP 10.2
  (:mod:`vectors_gen.ode_vectors`), from every model run, reference and coefficient check above.
* ``ode-verify [--small] [--jobs N]``: all of the above as checks, plus the cross-checks of every
  closed form against ``odefun``; without ``--small``, also the vector file regenerated and
  compared byte for byte with the committed one, and the coefficient table's pin
  (``--small``: the pytest subset, no vector file).
* ``ode-fd-check [--jobs N] [--json F]``: the start-step spread and the wrong-Jacobian detection
  behind the -FD-ERR bands (:mod:`vectors_gen.ode_fd_check`), cited by those rows.
"""

from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction
from pathlib import Path

from mpmath import mp, mpf, nstr

from vectors_gen import ode_fd_check
from vectors_gen import ode_model as om
from vectors_gen import ode_problems as op
from vectors_gen import ode_tableaus as ot
from vectors_gen import ode_vectors as ov

#: Fixed-step counts of the order runs (powers of two, so every step of HO's span 10 is exact).
ORDER_STEPS = {
    ("F64", om.Method.DOPRI5): (32, 64, 128, 256),
    ("F64", om.Method.DOP853): (8, 16, 32, 64),
    ("DD", om.Method.DOPRI5): (64, 128, 256),
    ("DD", om.Method.DOP853): (32, 64, 128),
}
DENSE_STEPS = (20, 40, 80)
#: Window the verify mode requires of every observed order (a sanity check of the model; the
#: registered windows come in ROADMAP 10.2).
ORDER_SLACK = 0.5
#: Cross-check of a closed form against odefun at 256 bits: far below any registered tolerance.
CROSSCHECK_BOUND = "1e-60"
SMALL_T = Fraction(1, 2)


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``ode-*`` subcommands to a subparsers object."""
    tab = sub.add_parser("ode-tableaus", help="verify DOPRI5 and refine/verify DOP853 (10.1)")
    tab.add_argument("--out", type=Path, help="write the coefficient table (CSV) here")
    ref = sub.add_parser("ode-references", help="references of the ADR-0012 problems (10.1)")
    ref.add_argument("--only", default="", help="only problems whose id contains this")
    ref.add_argument("--out", type=Path, help="output file (default: standard output)")
    mod = sub.add_parser("ode-model", help="run the ADR-0012 calibration model (10.1)")
    mod.add_argument("--only", default="", help="only run ids containing this substring")
    mod.add_argument("--small", action="store_true", help="the pytest subset")
    vec = sub.add_parser("ode-vectors", help="write tests/vectors/ode.toml (10.2)")
    vec.add_argument("--out", type=Path, help="output file (default: standard output)")
    vec.add_argument("--jobs", type=int, default=0, help="worker processes (0: all CPUs)")
    ver = sub.add_parser("ode-verify", help="every ODE generator check (10.1, 10.2)")
    ver.add_argument("--small", action="store_true", help="the pytest subset")
    ver.add_argument("--jobs", type=int, default=0, help="worker processes (0: all CPUs)")
    fdc = sub.add_parser("ode-fd-check", help="spread and detection of the -FD-ERR bands")
    fdc.add_argument("--jobs", type=int, default=0, help="worker processes (0: all CPUs)")
    fdc.add_argument("--json", type=Path, help="write every measurement here")


def tableau_findings(*, verbose: bool = True) -> list[str]:
    """Check DOPRI5 exactly and DOP853 after refinement; return the findings."""
    out: list[str] = []
    rep = ot.dopri5_check()
    for name, res in (("row sums", rep.row_sums), ("b order 5", rep.main),
                      ("b-hat order 4", rep.embedded), ("dense order 4", rep.dense)):  # fmt: skip
        if any(res):
            out.append(f"DOPRI5 {name}: {sum(1 for r in res if r)} nonzero exact residuals")
    if rep.main_order6_nonzero == 0:
        out.append("DOPRI5 b satisfies every order-6 condition: not the 5(4) pair")
    if verbose:
        print(f"DOPRI5: exact residuals 0 (row sums, b order 5, b-hat order 4, dense order 4 "
              f"at theta = k/8); {rep.main_order6_nonzero} order-6 conditions nonzero")  # fmt: skip
    d = ot.dop853_report()
    bound = mpf(ot.RESIDUAL_BOUND)
    for name, worst in d.max_residual.items():
        if worst > bound:
            out.append(f"DOP853 {name}: residual {nstr(worst, 3)} above {ot.RESIDUAL_BOUND}")
        if verbose:
            print(f"DOP853 {name}: max residual {nstr(worst, 3)} at {ot.CHECK_PREC} bits")
    if not d.agree_digits_ok:
        out.append(f"DOP853: refinements at {ot.WORK_PREC} and {ot.CHECK_PREC} bits differ")
    out += d.decimal_findings + d.closed_findings
    if verbose:
        print(f"DOP853: Gauss-Newton steps {d.newton_steps}, free directions "
              f"{d.free_directions}, largest dense row-relative deviation from the decimals "
              f"{nstr(d.dense_row_deviation, 3)}")  # fmt: skip
    return out


def crosscheck_findings(*, small: bool, verbose: bool = True) -> list[str]:
    """Every closed form (y, Phi, dy/dp, crossings) against odefun or g = 0."""
    out: list[str] = []
    bound = mpf(CROSSCHECK_BOUND)
    for p in op.PROBLEMS:
        if p.exact is None:
            continue
        t = SMALL_T if small else p.t_end
        worst = op.closed_form_crosscheck(p, t)
        if p.stm is not None:
            worst = max(worst, op.stm_crosscheck(p, t))
        worst = max(worst, op.crossing_check(p))
        if worst > bound:
            out.append(f"{p.pid}: closed form off odefun by {nstr(worst, 3)} at t = {t}")
        if verbose:
            print(f"{p.pid}: closed forms against odefun at t = {t}: {nstr(worst, 3)}")
    return out


def order_findings(*, verbose: bool = True) -> list[str]:
    """Observed fixed-step and dense orders on HO, each within ORDER_SLACK of the nominal."""
    out: list[str] = []
    for (backend, method), steps in ORDER_STEPS.items():
        orders = om.fixed_step_order(method, backend, steps)
        nominal = om.ORDER[method]
        dense = om.dense_order(method, backend, DENSE_STEPS)
        dnominal = om.DENSE_ORDER[method] + 1  # local interpolation error at mid-step
        if any(abs(o - nominal) > ORDER_SLACK for o in orders):
            out.append(f"{method.value} {backend}: fixed-step orders {orders}, not {nominal}")
        if any(abs(o - dnominal) > ORDER_SLACK for o in dense):
            out.append(f"{method.value} {backend}: dense local orders {dense}, not {dnominal}")
        if verbose:
            fo = ", ".join(f"{o:.3f}" for o in orders)
            do = ", ".join(f"{o:.3f}" for o in dense)
            print(f"ORDER {method.value} {backend}: fixed steps {steps}: {fo}; "
                  f"dense mid-step local, h = 10/{DENSE_STEPS}: {do}")  # fmt: skip
    return out


def model_findings(*, only: str = "", small: bool = False, verbose: bool = True) -> list[str]:
    """Run every registered model run; findings: a run that does not reach t_end, underflow."""
    out: list[str] = []
    for reg in om.registered_runs(small=small):
        if only not in reg.run_id:
            continue
        p = op.BY_ID[reg.problem]
        run = om.integrate(p, reg.opts, reg.backend)
        err = om.global_error(p, run) if run.termination is om.Termination.REACHED else None
        if verbose:
            print(om.format_run(reg, run, err), flush=True)
        if run.termination is not om.Termination.REACHED:
            out.append(f"{reg.run_id}: {run.termination.value}")
        if run.underflow:
            out.append(f"{reg.run_id}: an intermediate fell below the binary64 normal range")
    return out


def invariance_findings() -> list[str]:
    """Model checks of NUM-033: y and the steps unchanged by sensitivities (excluded).

    Also the NUM-033 controller check: the attempted step sizes recomputed from the recorded f64
    norms by :func:`vectors_gen.ode_model.recompute_steps`, with the constants of the vector file's
    ODE-CTRL-* rows (:func:`vectors_gen.ode_vectors.registered_controller`, not the model's
    ``ORDER`` or ``DEFAULT_CONTROLLER``), equal the run's.
    """
    out: list[str] = []
    p = op.BY_ID["HO"]
    for method in om.Method:
        base = om.integrate(p, om.Options(method, 1e-8, 1e-8), "F64")
        sens = om.integrate(p, om.Options(method, 1e-8, 1e-8, sensitivities=True), "F64")
        if sens.y[: p.dim] != base.y or sens.hs != base.hs:
            out.append(f"{method.value}: sensitivities (excluded) changed y or the steps")
        fac, facmin, facmax, alpha = ov.registered_controller()[method]
        again = om.recompute_steps(
            base.attempted[0], base.norms, fac=fac, facmin=facmin, facmax=facmax, alpha=alpha
        )
        if again[:-1] != base.attempted[:-1]:  # the last step is shortened to land on t_end
            out.append(f"{method.value}: step sizes are not those of the recorded f64 norms")
        with mp.workprec(op.REF_PREC):
            phi = p.stm(op._m(p.t_end)) if p.stm else []
            n = p.dim
            worst = max(abs(phi[r][c] - sens.y[n + r * n + c]) for r in range(n) for c in range(n))
        if worst > mpf("1e-6"):
            out.append(f"{method.value}: Phi off its closed form by {nstr(worst, 3)} at tol 1e-8")
    return out


def _workers(jobs: int) -> int:
    return jobs if jobs > 0 else max(1, os.cpu_count() or 1)


def vector_file_findings(workers: int) -> list[str]:
    """Regenerate ``tests/vectors/ode.toml``; compare it byte for byte with the committed file."""
    fresh = ov.render(ov.all_rows(workers))
    if not ov.VECTOR_FILE.exists():
        return [f"{ov.VECTOR_FILE} is missing"]
    return ov.toml_findings(ov.VECTOR_FILE.read_text(encoding="utf-8"), fresh)


def run(args: argparse.Namespace, source_sha: str) -> list[str]:  # noqa: PLR0911 - one per mode
    """Execute one ``ode-*`` mode; return the findings."""
    if args.cmd == "ode-tableaus":
        found = tableau_findings()
        if args.out is not None and not found:
            args.out.write_bytes(ot.tableau_text(source_sha).encode("utf-8"))
        return found
    if args.cmd == "ode-references":
        probs = [p for p in op.PROBLEMS if args.only in p.pid]
        text = op.references_text(probs, source_sha)
        if args.out is None:
            sys.stdout.write(text)
        else:
            args.out.write_bytes(text.encode("utf-8"))
        return []
    if args.cmd == "ode-model":
        found = order_findings() if not args.only else []
        return found + model_findings(only=args.only, small=args.small)
    if args.cmd == "ode-vectors":
        text = ov.render(ov.all_rows(_workers(args.jobs)))
        if args.out is None:
            sys.stdout.write(text)
        else:
            args.out.write_bytes(text.encode("utf-8"))
        return []
    if args.cmd == "ode-fd-check":
        return ode_fd_check.run(_workers(args.jobs), args.json)
    found = tableau_findings()
    found += crosscheck_findings(small=args.small)
    found += order_findings()
    found += invariance_findings()
    if args.small:
        found += model_findings(small=True)
        probs = [p for p in op.PROBLEMS if not p.odefun_reference]
        op.references_text(probs, source_sha)  # raises if 256 and 384 bits disagree
        return found
    # The full check: the vector file holds every model run, reference (256 and 384 bits) and
    # coefficient pin, so regenerating it byte for byte re-runs all of them.
    return found + vector_file_findings(_workers(args.jobs))
