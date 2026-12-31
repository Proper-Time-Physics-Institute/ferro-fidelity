# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``interp-*`` modes of ``python -m vectors_gen`` (ROADMAP 13.1; ADR-0019; TST-006).

:mod:`vectors_gen.interp_vectors` holds the model; ROADMAP 13.2 registers
``tests/vectors/interp.toml`` and its golden tables from it (:mod:`vectors_gen.interp_register`).

* ``interp-cases``: every registered bound case with its exact outputs (decimal, REF_BITS bits).
* ``interp-bounds``: per case and backend, each output's stated bound, the enclosure's error (the
  bound is proved for the case when it is at or above), the calibration model's largest error and
  the target (4 x, rounded up to two digits), and the correctly rounded result's error, all in
  units of the backend's operation bound.
* ``interp-behaviour``: every behaviour input and the error variant it gets, the Lagrange
  dual-number limitation at a node and the bilinear underflow edge.
* ``interp-truncation``: the truncation rows: the observed sup error and the documented remainder.
* ``interp-entry-checks``: how each "entry check" constant of ADR-0019 was resolved at 13.1.
* ``interp-verify``: every check (inputs binary64, the rounding model equal to binary64, every
  stated bound at or above its enclosure, the model and the rounded result, no underflow, the
  truncation remainders); exit status 1 on any finding.
* ``interp-vectors``: write ``tests/vectors/interp.toml``, ``interp_cases.csv`` and
  ``interp_behaviour.csv`` (ROADMAP 13.2).
* ``interp-vectors-verify``: every ``interp-verify`` check, then regenerate the three files and
  compare them byte for byte.
"""

from __future__ import annotations

import argparse
from fractions import Fraction

import mpmath
from mpmath import mp, mpf

from vectors_gen import interp_register as ir
from vectors_gen import interp_vectors as iv


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``interp-*`` subcommands to a subparsers object."""
    sub.add_parser("interp-cases", help="bound cases and their exact outputs (ROADMAP 13.1)")
    sub.add_parser("interp-bounds", help="stated bounds, enclosures, model and targets")
    sub.add_parser("interp-behaviour", help="behaviour inputs and their error variants")
    sub.add_parser("interp-truncation", help="truncation rows and their remainders")
    sub.add_parser("interp-entry-checks", help="the resolved entry checks of ADR-0019")
    sub.add_parser("interp-verify", help="every interpolation generator check")
    sub.add_parser("interp-vectors", help="write tests/vectors/interp.toml and its tables (13.2)")
    sub.add_parser("interp-vectors-verify", help="regenerate interp.toml and its tables (13.2)")


def dec(q: Fraction) -> str:
    """Return q in decimal at REF_BITS bits (40 significant digits)."""
    with mp.workprec(iv.REF_BITS):
        return str(mpmath.nstr(mpf(q.numerator) / q.denominator, 40))


def ratio(v: Fraction, backend: str) -> str:
    """Return v in units of the backend's operation bound, to four digits."""
    return f"{float(v / iv.unit(backend)):.4g}"


def case_lines() -> list[str]:
    """Return one line per case and backend: id, method, backends, exact outputs."""
    out = []
    for c in iv.cases():
        exact = [iv.Exact().val(v) for v in iv.run(iv.Exact(), c)]
        out.append(f"{c.cid} {c.method} {','.join(c.backends)}: " + "; ".join(map(dec, exact)))
    return out


def bound_lines() -> list[str]:
    """Return one line per output of every case and backend."""
    out = []
    for o in iv.outcomes():
        for j, (b, enc, mod, tgt, rnd) in enumerate(
            zip(o.bound, o.enclosure, o.model, o.target, o.rounded, strict=True)
        ):
            out.append(
                f"{o.case.cid} {o.backend} [{j}]: bound {ratio(b, o.backend)} "
                f"enclosure {ratio(enc, o.backend)} model {ratio(mod, o.backend)} "
                f"target {ratio(tgt, o.backend)} rounded {ratio(rnd, o.backend)}"
            )
    return out


def behaviour_lines() -> list[str]:
    """Return the behaviour rows, the dual-number limitation and the underflow edge."""
    out = [f"{bid}: {err or 'Ok'}" for bid, err in iv.behaviour()]
    branch, exact = iv.lagrange_dual_at_node()
    out.append(f"LAGRANGE-DUAL-AT-NODE: branch derivative {branch}, exact p'(1) = {exact}")
    ex, got, bnd, tiny = iv.bilinear_underflow_edge()
    out.append(
        f"BILINEAR-UNDERFLOW-EDGE: exact {dec(ex)}, binary64 {dec(got)}, stated {dec(bnd)}, "
        f"{tiny} results below the binary64 normal range (the bound assumes none)"
    )
    return out


def truncation_lines() -> list[str]:
    """Return the truncation rows."""
    out = []
    for r in iv.truncation_rows():
        rem = "not claimed" if r.remainder is None else mpmath.nstr(r.remainder, 12)
        out.append(f"{r.tid}: observed {mpmath.nstr(r.observed, 12)} remainder {rem}")
    return out


def run(args: argparse.Namespace, source_sha: str) -> list[str]:
    """Execute one ``interp-*`` mode; return the findings."""
    del source_sha
    parts = {
        "interp-cases": case_lines,
        "interp-bounds": bound_lines,
        "interp-behaviour": behaviour_lines,
        "interp-truncation": truncation_lines,
        "interp-entry-checks": iv.entry_lines,
    }
    if args.cmd in parts:
        for line in parts[args.cmd]():
            print(line)
        return []
    if args.cmd == "interp-vectors":
        ir.write(ir.generate())
        print(f"interp-vectors: wrote {ir.VECTOR_FILE.name}, {', '.join(ir.TABLES)}")
        return []
    found = iv.verify()
    if args.cmd == "interp-vectors-verify":
        found += ir.file_findings(ir.generate())
    print(f"interp-verify: {'no finding' if not found else f'{len(found)} findings'}")
    return found
