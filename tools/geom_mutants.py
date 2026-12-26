# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Mutant run of the geometry error model (ROADMAP 14.1; TST-006, NUM-050, NUM-051).

Each mutant replaces one exact fragment of ``vectors_gen/geom_model.py`` (bound constants, operation
order, signs, branch rules, refusals, thresholds within a factor 2, the tie rule, the higher-order
terms of the closed forms, Dot2) and runs ``tests/test_vectors_gen_geom.py``; every mutant must
make it fail. Bytecode is off and every ``__pycache__`` under ``tools/`` is cleared before each run,
so a mutant of the same length written within the same second cannot reuse stale bytecode, and the
original file is restored in a ``finally`` block.

Usage (from ``tools/``): ``uv run python geom_mutants.py``; the exit code is 1 if any mutant
survives. It takes several minutes (one pytest run per mutant).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
MODEL = TOOLS / "vectors_gen" / "geom_model.py"
TEST = "tests/test_vectors_gen_geom.py"

#: (name, original fragment, replacement); each fragment occurs exactly once in the model.
MUTANTS: list[tuple[str, str, str]] = [
    (
        "bound_dot g2",
        "    return gamma(3, p.eps)\n\n\ndef bound_cross_component",
        "    return gamma(2, p.eps)\n\n\ndef bound_cross_component",
    ),
    (
        "cross norm sqrt2",
        "    return mpmath.sqrt(2) * gamma(2, p.eps)\n\n\ndef bound_norm_sq",
        "    return gamma(2, p.eps)\n\n\ndef bound_norm_sq",
    ),
    (
        "then g4 halved",
        "    return 2 * gamma(4, p.eps)\n\n\ndef bound_then",
        "    return gamma(4, p.eps)\n\n\ndef bound_then",
    ),
    ("rho_d 2g2", "    rho_d = 2 * g2 * (1 + dm)", "    rho_d = g2 * (1 + dm)"),
    (
        "apply 2dm",
        "    return mpmath.sqrt(3) * (g3 * (1 + 2 * dm + dmr) + dmr) + 2 * dm",
        "    return mpmath.sqrt(3) * (g3 * (1 + 2 * dm + dmr) + dmr) + dm",
    ),
    (
        "shepperd tr dropped",
        "    e1 = a_k + tr + e * (4 + 5 * eta + a_k + tr)",
        "    e1 = a_k + e * (4 + 5 * eta + a_k + tr)",
    ),
    (
        "to_matrix M01 sign",
        "(diag(q2, q3), off(q1, q2, q0, q3, False)",
        "(diag(q2, q3), off(q1, q2, q0, q3, True)",
    ),
    (
        "shepperd pivot1 q0",
        "        q = (\n            ar.div(ar.sub(m[2][1], m[1][2]), f),\n            qk,",
        "        q = (\n            ar.div(ar.sub(m[1][2], m[2][1]), f),\n            qk,",
    ),
    (
        "canonical zeros",
        "    return tuple(ar.c(0) if _mpf(c) == 0 else c for c in out)",
        "    return tuple(out)",
    ),
    ("det check removed", "    if abs(_mpf(ar.sub(det, ar.c(1)))) > tau_o:", "    if False:"),
    (
        "euler TB gamma sign",
        "        gam = ar.atan2(-p * m[i][j], m[i][i])",
        "        gam = ar.atan2(p * m[i][j], m[i][i])",
    ),
    ("rate half dropped", "    return (r[0] / 2, r[1] / 2, r[2] / 2, r[3] / 2)", "    return r"),
    (
        "axis-angle eps dropped",
        "    vec = p.s * (1 + m) * (1 + p.eps) + m * (1 + p.eps) + p.eps",
        "    vec = p.s * (1 + m) * (1 + p.eps) + m * (1 + p.eps)",
    ),
    (
        "between e_c",
        "    e_c = e_dot + p.eps * (2 + e_dot)",
        "    e_c = e_dot + p.eps * (1 + e_dot)",
    ),
    ("two_sum", "    return x, (a - (x - z)) + (b - z)", "    return x, (b - z)"),
    (
        "m_norm eps",
        "    return (1 + p.eps_div) / (1 - nu(p)) - 1",
        "    return (1 + p.eps) / (1 - nu(p)) - 1",
    ),
    (
        "gimbal alpha",
        "        return ar.atan2(p * m[mm][j], m[j][j]), beta, ar.c(0), True",
        "        return ar.atan2(m[mm][j], m[j][j]), beta, ar.c(0), True",
    ),
    (
        "triad g3 dropped",
        "    return ev + eu + ev * eu + g3 * (r3 + ev) * (r3 + eu)",
        "    return ev + eu + ev * eu",
    ),
    (
        "outer D proper",
        "        return mpmath.sqrt(2) * e_o\n    return mpmath.sqrt(e_d**2 + e_o**2)",
        "        return e_o\n    return mpmath.sqrt(e_d**2 + e_o**2)",
    ),
    (
        "anti apply term",
        "    return mpmath.sqrt(2 * (th.tau_b + c_d)) + 2 * a_dot + bound_apply(p)",
        "    return mpmath.sqrt(2 * (th.tau_b + c_d)) + 2 * a_dot",
    ),
    (
        "anti c_d is rho_d",
        "    c_d, _ = between_errors(p)\n    m = m_norm(p)\n    g2 = gamma(2, p.eps)",
        "    c_d = to_matrix_entry_errors(p)[0]\n    m = m_norm(p)\n    g2 = gamma(2, p.eps)",
    ),
    (
        "eta_of_tau_o zero",
        "    return 3 * (th.tau_o + 4 * gamma(3, p.eps) + 2 * p.eps)",
        "    return 0 * (th.tau_o + 4 * gamma(3, p.eps) + 2 * p.eps)",
    ),
    ("NotOrthonormal removed", "    if worst > tau_o:", "    if False:"),
    ("TRIAD Parallel removed", "        if _mpf(norm(ar, x)) < tau_t:", "        if False:"),
    ("orthogonal largest", "    k = mags.index(min(mags))", "    k = mags.index(max(mags))"),
    (
        "Shepperd tie last",
        "    return tv.index(max(tv)), t",
        "    return 3 - tv[::-1].index(max(tv)), t",
    ),
    ("outer D/rho", "    return d / (_mpf(radius) - d) + p.a", "    return d / _mpf(radius) + p.a"),
    (
        "angular velocity 1-dq",
        "    return 2 * mpmath.sqrt(3) * gamma(4, p.eps) + 2 * abs(_mpf(dq)) / (1 - abs(_mpf(dq)))",
        "    return 2 * mpmath.sqrt(3) * gamma(4, p.eps) + 2 * abs(_mpf(dq))",
    ),
    (
        "angle D not D/(1-D)",
        "    return d / (1 - d) + p.a\n\n\ndef bound_hamilton_rel",
        "    return d + p.a\n\n\ndef bound_hamilton_rel",
    ),
    (
        "chord t(1-t)",
        "    return mpmath.sqrt(2 - 2 * mpmath.sqrt(1 - t * t))",
        "    return t * (1 - t)",
    ),
    (
        "angular velocity sqrt3",
        "    return 2 * mpmath.sqrt(3) * gamma(4, p.eps) + 2 * abs(_mpf(dq)) / (1 - abs(_mpf(dq)))",
        "    return 2 * gamma(4, p.eps) + 2 * abs(_mpf(dq)) / (1 - abs(_mpf(dq)))",
    ),
    (
        "angle atan2 term",
        "    return d / (1 - d) + p.a\n\n\ndef bound_hamilton_rel",
        "    return d / (1 - d)\n\n\ndef bound_hamilton_rel",
    ),
    (
        "from_matrix NonFinite removed",
        "    if not all(mpmath.isfinite(_mpf(x)) for row in m for x in row):\n"
        '        raise GeomError("NonFinite")\n    cols',
        '    if False:\n        raise GeomError("NonFinite")\n    cols',
    ),
    ("tau_O x2", "    if worst > tau_o:", "    if worst > 2 * tau_o:"),
    ("tau_O /2", "    if worst > tau_o:", "    if worst > tau_o / 2:"),
    ("tau_B x2", "    if _mpf(c) < tau_b:", "    if _mpf(c) < 2 * tau_b:"),
    ("tau_B /2", "    if _mpf(c) < tau_b:", "    if _mpf(c) < tau_b / 2:"),
    ("tau_E x2", "    if _mpf(small) < tau_e:", "    if _mpf(small) < 2 * tau_e:"),
    ("tau_E /2", "    if _mpf(small) < tau_e:", "    if _mpf(small) < tau_e / 2:"),
    (
        "tau_T x2",
        "        if _mpf(norm(ar, x)) < tau_t:",
        "        if _mpf(norm(ar, x)) < 2 * tau_t:",
    ),
    (
        "tau_T /2",
        "        if _mpf(norm(ar, x)) < tau_t:",
        "        if _mpf(norm(ar, x)) < tau_t / 2:",
    ),
]


def _clear_bytecode() -> None:
    for cache in TOOLS.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def main() -> int:
    """Run every mutant; return 1 if any survives."""
    original = MODEL.read_text(encoding="utf-8")
    for name, old, _ in MUTANTS:
        if original.count(old) != 1:
            print(f"fragment of mutant {name!r} does not occur exactly once")
            return 2
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    survivors: list[str] = []
    try:
        for name, old, new in MUTANTS:
            MODEL.write_text(original.replace(old, new), encoding="utf-8")
            _clear_bytecode()
            run = subprocess.run(  # noqa: S603 - fixed argument list
                ["uv", "run", "pytest", "-x", "-q", "-p", "no:cacheprovider", TEST],  # noqa: S607
                cwd=TOOLS,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            killed = run.returncode != 0
            print(("KILLED   " if killed else "SURVIVED ") + name, flush=True)
            if not killed:
                survivors.append(name)
    finally:
        MODEL.write_text(original, encoding="utf-8")
        _clear_bytecode()
    print(f"{len(MUTANTS)} mutants, {len(MUTANTS) - len(survivors)} killed, survivors: {survivors}")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
