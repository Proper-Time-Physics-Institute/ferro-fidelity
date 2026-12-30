# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``geom-*`` modes of ``python -m vectors_gen`` (ROADMAP 14.1 and 14.2; ADR-0020; TST-006).

:mod:`vectors_gen.geom_model` holds the model (``docs/validation/geom-error-model-14.1.md`` the
proofs); ROADMAP 14.2 registers ``tests/vectors/geom.toml`` and its golden tables from it
(:mod:`vectors_gen.geom_vectors`).

* ``geom-bounds``: every closed-form bound and threshold per backend, in units of the backend's eps,
  with its first-order constant.
* ``geom-conventions``: the conventions checked exactly (active rotation, ``then``, ``to_matrix``,
  Shepperd at every pivot, ``inverse``, the twelve Euler sequences and their gimbal-lock rule,
  kinematics, the canonical sign, the reflection refused by E1), and the behaviour per backend
  (NotOrthonormal, ZeroVector, NonFinite, the antiparallel ``between`` of e_i and -e_i, TRIAD's
  Parallel, Shepperd's tie rule), with every threshold (tau_O, tau_B, tau_E, tau_T) probed at half
  and twice its value and from_matrix's NonFinite guard.
* ``geom-dot2``: Dot2 and the compensated cross product in exact binary64 against exact rationals,
  and the range rule.
* ``geom-model [--small]``: every bound against the binary64 model and the perturbed model (every
  operation at its full registered bound, five sign patterns) on the registered input families.
* ``geom-sources``: the entry checks of ADR-0020's source-checks section and their outcome.
* ``geom-verify [--small]``: all of the above; a finding is any measured error above its bound, any
  convention mismatch, any refused registered input, or a source check without an outcome.
* ``geom-vectors``: write ``tests/vectors/geom.toml`` and its three golden tables (ROADMAP 14.2,
  :mod:`vectors_gen.geom_vectors`).
* ``geom-vectors-verify``: regenerate the four files and compare them byte for byte (python CI
  job).
"""

from __future__ import annotations

import argparse

import mpmath
from mpmath import mp

from vectors_gen import geom_model as gm


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``geom-*`` subcommands to a subparsers object."""
    sub.add_parser("geom-bounds", help="ADR-0020 bounds and thresholds per backend (ROADMAP 14.1)")
    sub.add_parser("geom-conventions", help="the conventions of ADR-0020, checked exactly")
    sub.add_parser("geom-dot2", help="Dot2 and cross_accurate against exact rationals")
    mo = sub.add_parser("geom-model", help="every bound against the binary64 and perturbed models")
    mo.add_argument("--small", action="store_true", help="the pytest subset of the families")
    sub.add_parser("geom-sources", help="the entry checks of ADR-0020's source-checks section")
    ve = sub.add_parser("geom-verify", help="every geom check")
    ve.add_argument("--small", action="store_true", help="the pytest subset of the families")
    sub.add_parser("geom-vectors", help="write tests/vectors/geom.toml and its tables (14.2)")
    sub.add_parser("geom-vectors-verify", help="regenerate geom.toml and its tables (14.2)")


def bound_lines() -> tuple[list[str], list[str]]:
    """Return the bound table per backend (a finding if a closed form leaves its leading term)."""
    lines: list[str] = []
    found: list[str] = []
    with mp.workprec(gm.REF_BITS):
        for bk, p in gm.PARAMS.items():
            lines.append(f"GEOM-BOUNDS {bk}: eps = {mpmath.nstr(p.eps, 8)}")
            for name, v in gm.bound_table(p):
                lines.append(f"  {name}: {mpmath.nstr(v, 8)} ({mpmath.nstr(v / p.eps, 8)} eps)")
            found += gm.first_order_findings(p)
    return lines, found


def convention_lines() -> tuple[list[str], list[str]]:
    """Run the exact convention checks."""
    found = gm.convention_findings() + gm.behaviour_findings()
    return [f"GEOM-CONVENTIONS: {len(gm.SEQUENCES)} sequences, {len(found)} findings"], found


def dot2_lines() -> tuple[list[str], list[str]]:
    """Dot2 and cross2 against exact rationals."""
    found, worst = gm.dot2_findings()
    return [f"GEOM-DOT2: worst error / bound {worst['dot2_worst_ratio']:.4f}"], found


def model_lines(small: bool) -> tuple[list[str], list[str]]:
    """Run the model: the largest error / bound per backend and operation."""
    rep = gm.model_findings(small=small)
    best: dict[tuple[str, str], float] = {}
    for (bk, _, op), v in rep.worst.items():
        best[bk, op] = max(best.get((bk, op), 0.0), v)
    lines = [
        f"GEOM-MODEL {bk} {op}: largest error / bound {v:.4f}"
        for (bk, op), v in sorted(best.items())
    ]
    found = list(rep.found)
    missing = gm.expected_operations() - {op for _, op in best}
    found += [f"GEOM-MODEL: operation {op} never measured" for op in sorted(missing)]
    return lines, found


def source_lines() -> tuple[list[str], list[str]]:
    """Return the source entry checks and their outcome."""
    lines = [f"GEOM-SOURCE {c.source}: {c.status}: {c.outcome}" for c in gm.SOURCE_CHECKS]
    found = [f"GEOM-SOURCE {c.source}: no outcome" for c in gm.SOURCE_CHECKS if not c.outcome]
    return lines, found


def run(args: argparse.Namespace, source_sha: str) -> list[str]:
    """Execute one ``geom-*`` mode; return the findings."""
    small = getattr(args, "small", False)
    if args.cmd in ("geom-vectors", "geom-vectors-verify"):
        from vectors_gen import geom_vectors as gv  # noqa: PLC0415 - only these modes need it

        files = gv.generate()
        if args.cmd == "geom-vectors":
            gv.write(files)
            print(f"geom-vectors: wrote {gv.VECTOR_FILE} and {len(files.tables)} tables")
            return []
        found = gv.file_findings(files)
        for f in found:
            print(f)
        print(f"geom-vectors-verify: {'identical' if not found else f'{len(found)} findings'}")
        return found
    if args.cmd == "geom-bounds":
        lines, found = bound_lines()
    elif args.cmd == "geom-conventions":
        lines, found = convention_lines()
    elif args.cmd == "geom-dot2":
        lines, found = dot2_lines()
    elif args.cmd == "geom-model":
        lines, found = model_lines(small)
    elif args.cmd == "geom-sources":
        lines, found = source_lines()
    else:
        lines, found = [f"GEOM-VERIFY source sha256 {source_sha}"], []
        for part in (
            bound_lines(),
            convention_lines(),
            dot2_lines(),
            model_lines(small),
            source_lines(),
        ):
            lines += part[0]
            found += part[1]
        lines.append(f"geom-verify: {'no finding' if not found else f'{len(found)} findings'}")
    lines += found
    print("\n".join(lines))
    return found
