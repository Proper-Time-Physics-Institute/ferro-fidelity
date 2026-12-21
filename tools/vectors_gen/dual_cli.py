# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``dual-*`` modes of ``python -m vectors_gen`` (ROADMAP 11.1; ADR-0013; TST-006).

* ``dual-tables [--only OP] [--small] [--out F]``: the per-operation derivative golden table
  (:mod:`vectors_gen.dual_ops`): every grid point and direction with its exact derivative at 256
  bits (checked at 384) and its weight W. Nothing it writes is committed in 11.1.
* ``dual-model [--only OP] [--small]``: the calibration model on every grid, one line per operation
  and backend: the largest error normalised by u W, correctly rounded and with every base operation
  at its registered bound (powf in both coefficient forms).
* ``dual-compose [--small]``: the composition functions (:mod:`vectors_gen.dual_compose`): the
  model's Jacobian error (row-normalised, in u) and the central-difference deviation.
* ``dual-conventions``: the ADR-0013 D1 cases (:mod:`vectors_gen.dual_conv`) on the f64 and
  double-double convention models (both must give the ADR's values).
* ``dual-vectors [--jobs N]``: write ``tests/vectors/dual.toml`` and the golden tables
  ``tests/vectors/golden/dual_derivatives.csv`` and ``dual_compositions.csv`` (ROADMAP 11.2,
  :mod:`vectors_gen.dual_vectors`).
* ``dual-verify [--small] [--jobs N]``: every check: the exact derivatives at two precisions, the
  closed forms against a numerical derivative (operations and compositions), the conventions against
  the ADR on both backends (double-double since the fix of issue #26), and the model's correctly
  rounded errors below :data:`CR_SANITY` (a wrong rule gives errors of order 1/u); without
  ``--small`` it also regenerates the three files of ``dual-vectors`` and compares them with the
  committed ones byte for byte.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mpmath import mpf, nstr

from vectors_gen import dual_compose as dcp
from vectors_gen import dual_conv as dc
from vectors_gen import dual_model as dm
from vectors_gen import dual_ops as do
from vectors_gen import dual_vectors as dv

#: Sanity ceiling of a correctly rounded rule's normalised error (a handful of roundings, below
#: 2^5 u even with the powf literal form in double-double); not a registered bound.
CR_SANITY = 64
#: Measurements exempt from CR_SANITY: the literal powf coefficient y powf(x, y - 1), reported
#: only as a comparison since ADR-0013's amendment of 2026-12-20 adopted the reuse form
#: y (powf(x, y)/x), rounds y - 1 and loses up to about 43 u^2 in double-double (the reuse form
#: about 2 u^2).
CR_EXEMPT = frozenset({("powf[literal]", "DD")})
#: Sanity ceiling of a composition's correctly rounded row-normalised error (in u).
COMPOSE_SANITY = 64
#: Ceiling of the closed forms' disagreement with the numerical derivative (normalised).
DIFF_CEILING = do.DIFF_REL
#: Grid points of the numerical-derivative cross-check per operation and backend (full and small).
DIFF_POINTS = (6, 2)


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``dual-*`` subcommands to a subparsers object."""
    tab = sub.add_parser("dual-tables", help="per-operation derivative golden table (11.1)")
    tab.add_argument("--only", default="", help="only operations whose name contains this")
    tab.add_argument("--small", action="store_true", help="the pytest subset of points")
    tab.add_argument("--out", type=Path, help="output file (default: standard output)")
    mod = sub.add_parser("dual-model", help="run the ADR-0013 calibration model (11.1)")
    mod.add_argument("--only", default="", help="only operations whose name contains this")
    mod.add_argument("--small", action="store_true", help="the pytest subset of points")
    com = sub.add_parser("dual-compose", help="composition functions and central differences")
    com.add_argument("--small", action="store_true", help="the pytest subset of points")
    sub.add_parser("dual-conventions", help="the ADR-0013 D1 convention cases")
    vec = sub.add_parser("dual-vectors", help="write tests/vectors/dual.toml and its tables (11.2)")
    vec.add_argument("--jobs", type=int, default=1, help="worker processes for the model")
    ver = sub.add_parser("dual-verify", help="every dual-number generator check (11.1, 11.2)")
    ver.add_argument("--small", action="store_true", help="the pytest subset")
    ver.add_argument("--jobs", type=int, default=1, help="worker processes for the model")


def _names(only: str) -> list[str]:
    return [n for n in do.OPS if only in n]


def header(source_sha: str, command: str, points: int) -> str:
    """Return the table's comment header (provenance of every value)."""
    return "\n".join([
        "# ferro-fidelity dual-number derivative golden table (ROADMAP 11.1, ADR-0013, TST-006)",
        f"# generator_source_sha256: {source_sha}",
        f"# command: python -m vectors_gen {command}",
        f"# exact derivative: closed-form partials at {do.PREC} bits, checked at "
        f"{do.CHECK_PREC} bits; {do.DIGITS} significant digits; points per grid: {points}",
        "# args, directions: binary64 hex (f64) or hi:lo double words (double-double)",
    ]) + "\n"  # fmt: skip


def model_findings(*, only: str = "", small: bool = False, verbose: bool = True) -> list[str]:
    """Model errors on every grid; findings: a correctly rounded error above CR_SANITY."""
    out: list[str] = []
    pts = do.SMALL_POINTS if small else do.POINTS
    for name in _names(only):
        forms = dm.POWF_FORMS if name == "powf" else (dm.POWF_RULE,)
        for backend in dm.BACKENDS:
            for form in forms:
                m = do.measure(name, backend, pts, form)
                label = f"{name}[{form}]" if name == "powf" else name
                if verbose:
                    print(f"DUAL-MODEL {label} {backend}: cr {nstr(m.cr, 4)} at {m.cr_at or '-'}"
                          f", at bound {nstr(m.worst, 4)} at {m.worst_at or '-'}; "
                          f"{m.components} components, {m.sampled} sign-sampled; "
                          f"precisions agree to {nstr(m.agree, 2)}", flush=True)  # fmt: skip
                if m.cr > CR_SANITY and (label, backend) not in CR_EXEMPT:
                    out.append(f"{label} {backend}: correctly rounded error {nstr(m.cr, 4)} u")
                if m.agree > do.AGREE_REL:
                    out.append(f"{label} {backend}: {do.PREC} and {do.CHECK_PREC} bits differ")
    return out


def diff_findings(*, small: bool, verbose: bool = True) -> list[str]:
    """Check closed-form partials and Jacobians against a numerical derivative."""
    out: list[str] = []
    n = DIFF_POINTS[1] if small else DIFF_POINTS[0]
    worst = mpf(0)
    for name in do.OPS:
        for backend in dm.BACKENDS:
            for case in do.grid(name, backend, n):
                w = do.diff_crosscheck(case)
                worst = max(worst, w)
                if w > DIFF_CEILING:
                    out.append(f"{name} {backend} {case.index}: partials off by {nstr(w, 3)}")
    for fn in dcp.FUNCTIONS:
        for backend in dm.BACKENDS:
            for pt in dcp.points(fn, backend, n):
                w = dcp.diff_crosscheck(fn, [do.value(p) for p in pt])
                worst = max(worst, w)
                if w > DIFF_CEILING:
                    out.append(
                        f"{fn.fid} {backend}: Jacobian off the numerical derivative by {nstr(w, 3)}"
                    )
    if verbose:
        print(f"closed forms against the numerical derivative: largest difference {nstr(worst, 3)}")
    return out


def compose_findings(*, small: bool, verbose: bool = True) -> list[str]:
    """Composition errors of the model; findings: a correctly rounded error above the sanity."""
    out: list[str] = []
    pts = dcp.SMALL_POINTS if small else dcp.POINTS
    for fn in dcp.FUNCTIONS:
        for backend in dm.BACKENDS:
            m = dcp.measure(fn, backend, pts)
            if verbose:
                print(f"DUAL-COMPOSE {fn.fid} {backend}: dual {nstr(m.dual, 4)} u (row-normalised)"
                      f", central differences {nstr(m.cd, 4)} relative, {m.points} points; "
                      f"{fn.description}", flush=True)  # fmt: skip
            if m.dual > COMPOSE_SANITY:
                out.append(f"{fn.fid} {backend}: dual error {nstr(m.dual, 4)} u")
            if m.diff > DIFF_CEILING:
                out.append(
                    f"{fn.fid} {backend}: Jacobian off the numerical one by {nstr(m.diff, 3)}"
                )
    return out


def convention_findings(*, verbose: bool = True) -> list[str]:
    """Both backends' conventions against the ADR (failures; since the fix of issue #26)."""
    if verbose:
        for c in dc.CASES:
            f = dc.evaluate(c, "F64")
            d = dc.evaluate(c, "DD")
            exp = "undecided" if c.expected is None else ", ".join(c.expected)
            print(
                f"DUAL-CONV-{c.cid} {c.op}{c.args}: ADR [{exp}]; f64 {f.derivs}; "
                f"double-double {d.derivs}{' (non-finite path)' if d.nonfinite else ''}"
            )
        print(f"double-double non-finite paths (information): {' '.join(dc.nonfinite_cases())}")
        for line in dc.undecided():
            print(f"finding (undecided): {line}")
    return dc.failures("F64") + dc.failures("DD") + [f"undecided: {u}" for u in dc.undecided()]


def run(args: argparse.Namespace, source_sha: str) -> list[str]:
    """Execute one ``dual-*`` mode; return the findings."""
    if args.cmd == "dual-tables":
        pts = do.SMALL_POINTS if args.small else do.POINTS
        cmd = "dual-tables" + (f" --only {args.only}" if args.only else "") + (
            " --small" if args.small else "")  # fmt: skip
        text = do.table_text(_names(args.only), dm.BACKENDS, pts, header(source_sha, cmd, pts))
        if args.out is None:
            sys.stdout.write(text)
        else:
            args.out.write_bytes(text.encode("utf-8"))
        return []
    if args.cmd == "dual-model":
        return model_findings(only=args.only, small=args.small)
    if args.cmd == "dual-compose":
        return compose_findings(small=args.small)
    if args.cmd == "dual-conventions":
        return convention_findings()
    if args.cmd == "dual-vectors":
        dv.write(dv.generate(args.jobs))
        print(f"wrote {dv.VECTOR_FILE}, {dv.GOLDEN_DIR / dv.DERIV_TABLE}, "
              f"{dv.GOLDEN_DIR / dv.COMPOSE_TABLE}")  # fmt: skip
        return []
    found = convention_findings()
    found += diff_findings(small=args.small)
    found += compose_findings(small=args.small)
    found += model_findings(small=args.small)
    # The table itself: two precisions must agree on every row (raises otherwise).
    pts = do.SMALL_POINTS if args.small else do.POINTS
    do.table_text(list(do.OPS), dm.BACKENDS, pts, header(source_sha, "dual-verify", pts))
    if not args.small:
        files = dv.generate(args.jobs)
        found += dv.file_findings(files)
        print(f"dual.toml and both golden tables regenerated: "
              f"{'identical' if not dv.file_findings(files) else 'DIFFERENT'}")  # fmt: skip
    return found
