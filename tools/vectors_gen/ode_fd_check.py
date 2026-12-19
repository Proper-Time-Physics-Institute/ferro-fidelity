# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The check behind the -FD-ERR bands of ``tests/vectors/ode.toml`` (mode ``ode-fd-check``).

The bands are the model's value times :data:`vectors_gen.ode_vectors.MARGIN` plus a rounding
floor (:func:`vectors_gen.ode_vectors.fd_band`). This mode measures, on the calibration model,
the two things the rows' ``tolerance_rationale`` states about them:

* **Spread** (:func:`spread`): the measure with the model's starting step, as a binary64, moved
  by ``k`` ulps, ``k`` in :data:`ULPS`. An implementation whose starting step differs from the
  model's in the last bits draws other rounding errors; the band must hold all of them. Reported
  per row: the largest measure, its ratio to the model's value and to the band, the rise above
  the model's value in units of ``EPSILON Y / delta``, and the floor over that rise.
* **Detection** (:func:`detection`): the measure with one entry ``(r, c)`` of the Jacobian
  wrong, for every entry of every problem (:data:`VARIANTS`: the sign flipped, or the entry
  times ``1 + 10^-k``), as a ratio to the row's band. A ratio above 1 is caught.

Findings: a spread measure above its band, a floor below :data:`FLOOR_COVER` times the largest
rise, or a sign flip not caught. ``--json F`` writes every measurement. Run:
``cd tools && uv run python -m vectors_gen ode-fd-check [--jobs N] [--json F]`` (about a minute
on 30 CPUs).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from mpmath import mpf

from vectors_gen import ode_model as om
from vectors_gen import ode_problems as op
from vectors_gen import ode_vectors as ov

#: Moves of the starting step, in ulps of its binary64 value.
ULPS = tuple(range(-4, 5))
#: Wrong Jacobians: the sign of one entry flipped, or one entry times 1 + 10^-k.
VARIANTS = ("flip", "1e-2", "1e-4", "1e-6")
#: The floor must cover the largest measured rise above the model's value at least this often.
FLOOR_COVER = 4


def fd_jobs() -> list[ov.Job]:
    """Return the eight -FD-ERR jobs of the vector file, in its order."""
    return [j for j in ov.all_jobs(accuracy=False) if j.kind == "fd"]


def perturbed(problem: op.Problem, entry: tuple[int, int], variant: str) -> op.Problem:
    """``problem`` with Jacobian entry ``entry`` sign-flipped or scaled by 1 + 10^-k."""
    jac = problem.jac
    if jac is None:
        msg = f"{problem.pid} has no Jacobian"
        raise ValueError(msg)
    r, c = entry

    def wrong(t: Any, y: Any) -> list[list[Any]]:  # noqa: ANN401 - mpf or Fraction
        m = [list(row) for row in jac(t, y)]
        m[r][c] = -m[r][c] if variant == "flip" else m[r][c] * (1 + mpf(variant))
        return m

    return dataclasses.replace(problem, jac=wrong)


def start_step(job: ov.Job, ulps: int) -> float:
    """Return the model's starting step of ``job`` as a binary64, moved by ``ulps`` ulps."""
    p = dataclasses.replace(op.BY_ID[job.pid], events=())
    h = float(om.integrate(p, ov._sens_opts(job, max_steps=1), job.backend).attempted[0])
    for _ in range(abs(ulps)):
        h = math.nextafter(h, math.inf if ulps > 0 else -math.inf)
    return h


def _task(arg: tuple[ov.Job, str, Any]) -> dict[str, Any]:
    job, kind, what = arg
    p = op.BY_ID[job.pid]
    if kind == "model":
        r = ov.fd_measure(p, job)
    elif kind == "ulps":
        r = ov.fd_measure(p, job, h0=start_step(job, what))
    else:
        entry, variant = what
        r = ov.fd_measure(perturbed(p, entry, variant), job)
    return {"row": f"{job.run_id}-FD-ERR", "kind": kind, "what": what, **r}


def measure(jobs: Sequence[ov.Job], workers: int, *, spread: bool = True,
            detect: bool = True) -> list[dict[str, Any]]:  # fmt: skip
    """Every measurement of the jobs: the model's, the spread and the wrong Jacobians."""
    args: list[tuple[ov.Job, str, Any]] = [(j, "model", None) for j in jobs]
    if spread:
        args += [(j, "ulps", k) for j in jobs for k in ULPS]
    if detect:
        for j in jobs:
            n = op.BY_ID[j.pid].dim
            args += [(j, "jac", ((r, c), v)) for r in range(n) for c in range(n) for v in VARIANTS]
    args.sort(key=lambda a: -(a[0].backend == "DD") - 2 * (a[0].pid == "BRUSSEL"))
    if workers <= 1:
        return [_task(a) for a in args]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_task, args, chunksize=1))


def _band(m: dict[str, Any], backend: str) -> float:
    return ov.fd_band(backend, m["fd"], m["steps"], m["ymax"])


def spread(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per row: the model's value, the band, the largest spread measure and its ratios."""
    out: dict[str, dict[str, float]] = {}
    for model in (m for m in results if m["kind"] == "model"):
        row = model["row"]
        b = row.split("-")[1]
        vals = [m["fd"] for m in results if m["row"] == row and m["kind"] == "ulps"]
        if not vals:
            continue
        unit = 2.0 ** -om.EPS_BITS[b] * model["ymax"] / float(ov.FD_DELTA[b])
        band = _band(model, b)
        raw = ov.FD_RUNS * math.sqrt(model["steps"]) * unit
        top = max(vals)
        rise = top - model["fd"]
        out[row] = {
            "model": model["fd"], "band": band, "max": top, "max_over_model": top / model["fd"],
            "max_over_band": top / band, "rise_units": rise / unit,
            "floor_over_rise": raw / rise if rise > 0 else math.inf,
        }  # fmt: skip
    return out


def detection(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    """Per row, per entry ``"(r,c)"``, per variant: the measure over the row's band."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    bands = {m["row"]: _band(m, m["row"].split("-")[1]) for m in results if m["kind"] == "model"}
    for m in results:
        if m["kind"] != "jac":
            continue
        (r, c), variant = m["what"]
        out.setdefault(m["row"], {}).setdefault(f"({r},{c})", {})[variant] = (
            m["fd"] / bands[m["row"]]
        )
    return out


def findings(
    sp: dict[str, dict[str, float]], det: dict[str, dict[str, dict[str, float]]]
) -> list[str]:
    """Find a spread measure above its band, a floor short of FLOOR_COVER, a flip not caught."""
    out: list[str] = []
    for row, s in sp.items():
        if s["max_over_band"] > 1:
            out.append(f"{row}: spread measure {s['max']:.3g} above the band {s['band']:.3g}")
        if s["floor_over_rise"] < FLOOR_COVER:
            out.append(f"{row}: floor only {s['floor_over_rise']:.2f} times the largest rise")
    for row, entries in det.items():
        for entry, ratios in entries.items():
            if ratios.get("flip", math.inf) <= 1:
                out.append(f"{row}: entry {entry} sign-flipped is not caught")
    return out


def report(sp: dict[str, dict[str, float]], det: dict[str, dict[str, dict[str, float]]]) -> str:
    """Format the two tables as text."""
    lines = ["row | model | band | max over +-4 ulps | max/model | max/band | rise/(EPS Y/delta)"
             " | floor/rise"]  # fmt: skip
    for row, s in sp.items():
        lines.append(f"{row} | {s['model']:.3g} | {s['band']:.2g} | {s['max']:.3g} | "
                     f"{s['max_over_model']:.2f} | {s['max_over_band']:.3f} | "
                     f"{s['rise_units']:.2f} | {s['floor_over_rise']:.2f}")  # fmt: skip
    lines.append("row | entry | " + " | ".join(VARIANTS) + "  (measure / band; > 1 is caught)")
    for row, entries in det.items():
        for entry, ratios in sorted(entries.items()):
            cells = " | ".join(f"{ratios[v]:.3g}" for v in VARIANTS)
            lines.append(f"{row} | {entry} | {cells}")
    return "\n".join(lines) + "\n"


def run(workers: int, json_out: Path | None) -> list[str]:
    """Measure, print both tables, optionally write the JSON; return the findings."""
    results = measure(fd_jobs(), workers)
    sp, det = spread(results), detection(results)
    print(report(sp, det), end="")
    if json_out is not None:
        json_out.write_text(json.dumps({"measurements": results, "spread": sp, "detection": det},
                                       indent=1, default=str) + "\n", encoding="utf-8")  # fmt: skip
    return findings(sp, det)
