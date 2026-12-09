# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ``-BWD`` rows of the Rust least-squares solver (ROADMAP 7.4, 7.5; NUM-021, TST-006).

``crates/ferro-fidelity-lsq/tests/data/lsq_bwd_export.csv`` holds the solution x_hat of every
least-squares ``-BWD`` run of ROADMAP 7.4 and (GLS) 7.5 (f64 and double-double, exact double
words, format
``ferro-fidelity-lsq-bwd-export/1``). The Rust test
``crates/ferro-fidelity-lsq/tests/num021_num022_least_squares.rs``
(``bwd_export_matches_the_committed_file``) recomputes the export from the solver and fails unless
it equals the committed file byte for byte; this test evaluates the committed file with the
generator's consumer, :func:`vectors_gen.lsq_vectors.bwd_export_findings` (eta_F/||[A_s, b]||_F at
256 bits, Walden, Karlson & Sun 1995 with theta = 1, against each row's bound gamma_(N_T)). So both
halves run on every PR: the Rust job ties the file to the solver, the python job ties the file to
the bound. A missing or unreadable file fails (it never skips), and so does any ``-BWD`` row of
the families of 7.4 and of GLS (7.5) without an exported solution; for GLS the measure is on the
exact whitened problem (``ref.scaled_problem`` whitens by the exact Cholesky factor of V) and the
bound is gamma_(N_T) + eps_W. The problems are rebuilt from the committed tables (every ``-BWD``
run has m <= 128, whose inputs, V included, are committed whole). No numeric literal is an
expected value (TST-001).
"""

from __future__ import annotations

import tomllib
from fractions import Fraction
from typing import Any

from mpmath import mpf

from vectors_gen import lsq_problems as probs
from vectors_gen import lsq_vectors as lv

EXPORT = lv.REPO / "crates" / "ferro-fidelity-lsq" / "tests" / "data" / "lsq_bwd_export.csv"


def _dd(text: str) -> tuple[float, float]:
    hi, lo = text.split(",")
    return (float.fromhex(hi), float.fromhex(lo))


def _problem(run_id: str, tables: dict[str, lv.Table]) -> probs.LsqProblem:
    """Rebuild the problem of a run id from its committed table (inputs as exact double words)."""
    _, prec, family, *rest = run_id.split("-")
    base = "-".join([family, *rest])
    table = tables[lv.FAMILY_TABLE[family]]
    # A run id writes "." of a problem name as "P" (GLS-RHO0.5 is GLS-RHO0P5).
    by_id = {k.replace(".", "P"): k for k in table.problems}
    name = next(by_id[f"{base}-{s}"] for s in (prec, "BOTH") if f"{base}-{s}" in by_id)
    tp = table.problems[name]
    m, n = tp.m, tp.n
    a = tuple(_dd(table.get(name, "A", str(i), str(j))) for j in range(n) for i in range(m))
    b = tuple(_dd(table.get(name, "b", str(i))) for i in range(m))
    weights = None
    if tp.flags == "diagonal weights":
        weights = tuple(_dd(table.get(name, "w", str(i))) for i in range(m))
    cov = None
    if tp.flags == "covariance V":
        # Column-major m x m from the table's upper triangle, mirrored.
        cov = tuple(
            _dd(table.get(name, "V", str(min(i, j)), str(max(i, j))))
            for j in range(m)
            for i in range(m)
        )
    return probs.LsqProblem(name, family, tp.precision, m, n, a, b, weights=weights, cov=cov)


# Verifies: NUM-021, TST-006
def test_rust_bwd_export_is_within_every_bwd_row() -> None:
    """Every least-squares -BWD run (7.4 and GLS, 7.5) has an exported x_hat within its bound."""
    export = lv.parse_bwd_export(EXPORT.read_text(encoding="utf-8"))
    data = tomllib.loads(lv.VECTOR_FILE.read_text(encoding="utf-8"))
    vectors: dict[str, dict[str, Any]] = {
        str(v["id"]): v
        for v in data["vector"]
        if str(v["id"]).endswith("-BWD") and not str(v["id"]).endswith("-CHOL-BWD")
    }
    assert any("-GLS-" in vid for vid in vectors)
    assert vectors
    run_ids = sorted(vid.removesuffix("-BWD") for vid in vectors)
    assert sorted(export) == run_ids
    names = {lv.FAMILY_TABLE[rid.split("-")[2]] for rid in run_ids}
    tables = {
        name: lv.parse_table((lv.GOLDEN_DIR / f"{name}.csv").read_bytes().decode("utf-8"))
        for name in names
    }
    problems = {rid: _problem(rid, tables) for rid in run_ids}
    assert lv.bwd_export_findings(export, problems, vectors) == []
    # The largest ratio to the bound per precision, for the record (pytest -s prints it).
    for tag in ("F64", "DD"):
        worst = max(
            (
                lv.bwd_ratio(problems[rid], export[rid])
                / mpf(Fraction(vectors[f"{rid}-BWD"]["tolerance"]["abs"])),
                rid,
            )
            for rid in run_ids
            if rid.split("-")[1] == tag
        )
        print(
            f"{tag}: largest eta_F/||[A_s, b]||_F over its bound {lv.short(worst[0])} ({worst[1]})"
        )
        assert worst[0] <= 1
