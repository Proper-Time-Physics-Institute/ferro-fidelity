# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The ADR-0010 calibration model is pinned and reproduces the rows calibrated on it.

Verifies: NUM-017, NUM-018, NUM-016, NUM-019
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from mpmath import mp, mpf

import quad_calibration as qc

TOOLS = Path(__file__).resolve().parents[1]
VECTORS = TOOLS.parent / "tests" / "vectors" / "quadrature.toml"
PIN = re.compile(r"tools/quad_calibration\.py \(sha256:([0-9a-f]{64})")
COUNT = re.compile(r"model count c = (\d+)")
TERM = re.compile(r"expected termination: ([a-z ]+?)(?:;|$| \()")
NAMES = {
    "Converged": "converged",
    "LevelLimit": "level limit",
    "IntervalResolution": "interval resolution",
    "RoundoffLimited": "roundoff limited",
    "CapacityExhausted": "capacity exhausted",
}
# A small deterministic subset: one Gauss-Kronrod run, one tanh-sinh run with a point closure, one
# plain-closure run that must stop at the resolution limit.
SUBSET = ("QUAD-F64-BJL03-GK", "QUAD-F64-APSIDAL1-TS", "QUAD-F64-BJL07-GKPLAIN")


def _rows() -> dict[str, dict[str, Any]]:
    with VECTORS.open("rb") as fh:
        return {v["id"]: v for v in tomllib.load(fh)["vector"]}


# Verifies: NUM-017, NUM-018, NUM-016
def test_calibrated_rows_pin_the_current_model() -> None:
    digest = hashlib.sha256((TOOLS / "quad_calibration.py").read_bytes()).hexdigest()
    pinned = {m for v in _rows().values() for m in PIN.findall(v["source"])}
    assert pinned == {digest}


# Verifies: NUM-017, NUM-018
@pytest.mark.parametrize("run_id", SUBSET)
def test_model_reproduces_the_recorded_count_and_termination(run_id: str) -> None:
    row = _rows()[f"{run_id}-EVALS"]
    count = COUNT.search(row["source"])
    term = TERM.search(row["quantity"])
    assert count is not None
    assert term is not None
    reg = next(r for r in qc.registered_runs() if r.run_id == run_id)
    first, second = qc.execute(reg), qc.execute(reg)
    assert first == second
    assert first.evaluations == int(count.group(1))
    assert NAMES[first.termination] == term.group(1)
    assert first.evaluations <= row["tolerance"]["abs"]


# Verifies: NUM-016
def test_kronrod_pair_is_symmetric_and_integrates_constants() -> None:
    table = qc.kronrod_table(qc.GK_PAIR["F64"])
    with mp.workdps(qc.KRONROD_DPS):
        xs = [mpf(x) for x in table.nodes]
        assert all(abs(a + b) < mpf(10) ** -(qc.KRONROD_DPS // 2) for a, b in
                   zip(xs, reversed(xs), strict=True))  # fmt: skip
        total = mp.fsum(mpf(w) for w in table.kronrod)
        gauss = mp.fsum(mpf(w) for w in table.gauss)
        assert abs(total - gauss) < mpf(10) ** -(qc.KRONROD_DPS // 2)
        assert len(table.nodes) == len(table.kronrod) == 2 * len(table.gauss) + 1


# Verifies: NUM-019
@pytest.mark.parametrize("run_id", ["QUAD-F64-BLIND-BUMP-TS", "QUAD-F64-BUDGET-TS"])
def test_model_reproduces_the_specified_plain_closure_counts(run_id: str) -> None:
    row = _rows()[f"{run_id}-EVALS"]
    reg = next(r for r in qc.registered_runs() if r.run_id == run_id)
    assert qc.execute(reg).evaluations == row["value"]
