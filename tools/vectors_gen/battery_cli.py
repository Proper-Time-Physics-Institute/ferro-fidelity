# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``battery-*`` modes of ``python -m vectors_gen`` (ROADMAP 12.1; ADR-0017; TST-006, TST-008).

Nothing these modes write is committed in 12.1; ROADMAP 12.2 registers
``tests/vectors/battery.toml`` from them (:mod:`vectors_gen.battery_model` holds the model).

* ``battery-nulls``: every closed-form null distribution against exhaustive enumeration at the
  small parameters, and the registered class probabilities (rank, linear complexity) summing to 1.
* ``battery-tails``: the B1 log-space tails (chi^2 with even nu, Poisson, binomial) against
  mpmath's regularized incomplete gamma and exact sums, with terms used and the stated bound on
  ln p; then every case rerun with each operation moved by its full registered bound (five sign
  patterns), its error within the stated bound (about 4 min).
* ``battery-nist``: the NIST SP 800-22 Rev. 1a worked examples: raw counts exactly, printed
  derived values through the reference path, exact-null values beside them.
* ``battery-sizes``: the size-to-parameter map, validity conditions, caps and cost model at every
  progressive size; the judgement counts K.
* ``battery-keys``: the run, calibration and follow-up seeds (disjoint, keys distinct) and the
  calibration criterion.
* ``battery-canaries [--small]``: the weak generators through the Python probe of the cheap
  families, at 2^20 bytes (2^16 with --small); the Philox4x64-10 control must not fail.
* ``battery-verify [--small]``: every check above; a finding is any mismatch, invalid size or
  control failure.
"""

from __future__ import annotations

import argparse

from mpmath import nstr

from vectors_gen import battery_model as bm

#: Canary probe size (bytes, as a power of two): full and --small.
CANARY_SIZE_EXP = (20, 16)


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``battery-*`` subcommands to a subparsers object."""
    sub.add_parser("battery-nulls", help="null distributions against enumeration (ROADMAP 12.1)")
    sub.add_parser("battery-tails", help="the B1 log-space tails against mpmath")
    sub.add_parser("battery-nist", help="the NIST SP 800-22 worked examples")
    sub.add_parser("battery-sizes", help="size-to-parameter map, validity, caps and cost")
    sub.add_parser("battery-keys", help="seeds, follow-up keys and the calibration criterion")
    ca = sub.add_parser("battery-canaries", help="the weak generators through the Python probe")
    ca.add_argument("--small", action="store_true", help="probe at 2^16 bytes")
    ve = sub.add_parser("battery-verify", help="every battery check")
    ve.add_argument("--small", action="store_true", help="canaries at 2^16 bytes")


def null_lines() -> tuple[list[str], list[str]]:
    """Return the null-distribution lines and findings."""
    lines = [
        f"BATTERY-NULLS enumeration: monobit n in {bm.SMALL_MONOBIT}; collision (n, k) in "
        f"{bm.SMALL_COLLISION}; rank in {bm.SMALL_RANK}; linear complexity n in {bm.SMALL_LC}; "
        f"gap (d, a, n) in {bm.SMALL_GAP}; walk lengths {bm.SMALL_WALK}"
    ]
    for rows, cols in bm.RANK_SHAPES:
        lines.append(
            f"BATTERY-RANK {rows}x{cols} classes "
            + ", ".join(nstr(bm.to_mp(c), 17) for c in bm.rank_classes(rows, cols))
        )
    lines.append(
        f"BATTERY-LC M = {bm.LC_BLOCK} classes "
        + ", ".join(nstr(bm.to_mp(c), 17) for c in bm.lc_class_probs(bm.LC_BLOCK))
        + " (NIST prints the limits "
        + ", ".join(str(float(c)) for c in bm.NIST_LC_PI)
        + ")"
    )
    lines.append(
        f"BATTERY-GAP p = {bm.GAP_P} t = {bm.GAP_T}: "
        + ", ".join(nstr(bm.to_mp(c), 10) for c in bm.gap_probs(bm.GAP_P, bm.GAP_T))
    )
    return lines, bm.null_failures()


def tail_lines() -> tuple[list[str], list[str]]:
    """Return the tail lines and findings."""
    found, rows = bm.tail_failures()
    lines = [
        f"BATTERY-TAIL {label} {status}: |ln p - ref| {nstr(err, 3)}, {terms} terms, stated "
        f"bound {nstr(bound, 4)} u^2"
        for label, status, err, terms, bound in rows
    ]
    lines.append(f"BATTERY-TAIL bound rows read: {', '.join(bm.BOUND_ROWS)}")
    cases = bm.perturb_cases()
    perturbed = bm.perturbed_failures(cases)
    lines.append(
        f"BATTERY-TAIL perturbed: {len(cases)} cases x {len(bm.PATTERNS)} patterns "
        f"({', '.join(bm.PATTERNS)}), every operation moved by its registered bound: "
        + ("every error within the stated bound" if not perturbed else f"{len(perturbed)} over")
    )
    return lines, found + perturbed


def key_lines() -> tuple[list[str], list[str]]:
    """Return the seed and calibration lines and findings."""
    k_c, p, q = bm.calibration()
    lines = [
        f"BATTERY-KEYS run seed {bm.RUN_SEED:#x}, calibration seed {bm.CAL_SEED:#x}, follow-up "
        f"seed {bm.FOLLOWUP_SEED:#x}; follow-up indices {bm.judgements(bm.SIZE_EXPS, bm.FORMS)}",
        f"BATTERY-CALIBRATION R = {bm.CAL_KEYS} keys at 2^{bm.CAL_SIZE_EXP} B: K_c = {k_c}, "
        f"window probability {p}, at most {q} keys with a suspicious first result "
        f"(the 1 - {bm.CAL_LEVEL} quantile of Binomial({bm.CAL_KEYS}, {p}))",
    ]
    return lines, bm.key_failures()


def run(args: argparse.Namespace, source_sha: str) -> list[str]:
    """Execute one ``battery-*`` mode; return the findings."""
    small = getattr(args, "small", False)
    parts = {
        "battery-nulls": null_lines,
        "battery-tails": tail_lines,
        "battery-nist": bm.nist_lines,
        "battery-sizes": bm.size_lines,
        "battery-keys": key_lines,
    }
    if args.cmd in parts:
        lines, found = parts[args.cmd]()
    elif args.cmd == "battery-canaries":
        lines, found = bm.canary_lines(CANARY_SIZE_EXP[small])
    else:
        lines, found = [f"BATTERY-VERIFY source sha256 {source_sha}"], []
        for part in (
            null_lines(),
            tail_lines(),
            bm.nist_lines(),
            bm.size_lines(),
            key_lines(),
            bm.canary_lines(CANARY_SIZE_EXP[small]),
        ):
            lines += part[0]
            found += part[1]
        lines.append(f"battery-verify: {'no finding' if not found else f'{len(found)} findings'}")
    print("\n".join(lines))
    return found
