# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
# Provenance: adapted from FerroAstro tools/check_layers.py at commit
# 2dafac1931f6c7c4366ba2ed642ea177331eefd9 (github.com/Proper-Time-Physics-Institute/FerroAstro);
# requirement and ADR IDs renumbered for ferro-fidelity.
"""Crate layering check over ``cargo metadata`` (DEP-005, ADR-0001 "Layers").

Layers: L0 arithmetic, L1 functions, L2 algorithms, L3 tooling (oracle, vector harness). Rules,
applied to dependencies between workspace crates:

* every workspace crate has a layer in :data:`LAYERS` (a new crate must be placed explicitly, and
  a new crate or layer needs an ADR, ADR-0001);
* a normal or build dependency points to the same or a lower layer, never upward (same-layer
  dependencies allowed by the maintainer decision of 2026-11-30), so L0 crates depend only on
  L0, L1 on L0 and L1, and L2 on L0, L1 and L2;
* a dev-dependency points to the same or a lower layer, or to a test-support crate
  (:data:`TEST_SUPPORT`);
* a test-support crate is never a normal or build dependency, except for the pairs listed in
  :data:`EXCEPTIONS`, each with its reason;
* the graph of all workspace edges (normal, build and dev) has no cycle.

Exit code 0 when the workspace obeys the rules; 1 otherwise.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Layers of ADR-0001. Planned crates (docs/governance/ROADMAP.md) are listed so that the table does
# not have to change when they arrive; listing a name here creates nothing.
LAYERS: dict[str, int] = {
    # L0 arithmetic
    "ferro-fidelity-gate": 0,  # PLACEHOLDER: removed when ferro-fidelity-real arrives
    "ferro-fidelity-real": 0,
    "ferro-fidelity-fixed": 0,
    # L1 functions
    "ferro-fidelity-special": 1,
    # L2 algorithms
    "ferro-fidelity-roots": 2,
    "ferro-fidelity-quad": 2,
    "ferro-fidelity-lsq": 2,
    "ferro-fidelity-fft": 2,
    "ferro-fidelity-rng": 2,
    # L3 tooling
    "ferro-fidelity-oracle": 3,
    "ferro-fidelity-vectors": 3,
}

# Dev-dependency-only crates (the vector harness, ADR-0003).
TEST_SUPPORT: frozenset[str] = frozenset({"ferro-fidelity-vectors"})

# (crate, dependency) -> reason. Each entry is a deliberate, documented deviation. None yet.
EXCEPTIONS: dict[tuple[str, str], str] = {}

Edge = tuple[str, str, str]  # (crate, dependency, kind: "normal" | "build" | "dev")


def workspace_edges(metadata: Mapping[str, Any]) -> tuple[list[str], list[Edge]]:
    """Return the workspace crate names and the edges between them from ``cargo metadata``."""
    members = set(metadata.get("workspace_members", []))
    packages = [p for p in metadata.get("packages", []) if p.get("id") in members]
    names = sorted(str(p["name"]) for p in packages)
    local = set(names)
    edges: list[Edge] = []
    for p in packages:
        for d in p.get("dependencies", []):
            dep = str(d["name"])  # the package name, also for renamed dependencies
            if dep in local:
                kind = d.get("kind") or "normal"
                if dep == p["name"] and kind == "dev":
                    # A self dev-dependency only turns on the crate's own features for its tests
                    # (e.g. to test an optional feature); it is not an edge between crates.
                    continue
                edges.append((str(p["name"]), dep, str(kind)))
    return names, sorted(set(edges))


def _cycles(names: Iterable[str], edges: Iterable[Edge]) -> list[list[str]]:
    graph: dict[str, list[str]] = {n: [] for n in names}
    for src, dst, _ in edges:
        graph.setdefault(src, []).append(dst)
        graph.setdefault(dst, [])
    white, grey, black = 0, 1, 2
    colour = dict.fromkeys(graph, white)
    found: list[list[str]] = []
    stack: list[str] = []

    def visit(node: str) -> None:
        colour[node] = grey
        stack.append(node)
        for nxt in sorted(graph[node]):
            if colour[nxt] == grey:
                found.append([*stack[stack.index(nxt) :], nxt])
            elif colour[nxt] == white:
                visit(nxt)
        stack.pop()
        colour[node] = black

    for n in sorted(graph):
        if colour[n] == white:
            visit(n)
    return found


def check(
    names: Iterable[str],
    edges: Iterable[Edge],
    layers: Mapping[str, int] = LAYERS,
    exceptions: Mapping[tuple[str, str], str] = EXCEPTIONS,
) -> list[str]:
    """Return one finding per violated rule (empty when the graph is clean)."""
    names = list(names)
    edges = list(edges)
    findings = [
        f"{n}: no layer assigned in tools/check_layers.py LAYERS" for n in names if n not in layers
    ]
    for src, dst, kind in edges:
        if src not in layers or dst not in layers:
            continue
        ls, ld = layers[src], layers[dst]
        if (src, dst) in exceptions:
            continue
        if kind == "dev":
            if dst not in TEST_SUPPORT and ld > ls:
                findings.append(f"{src} (L{ls}) dev-depends on {dst} (L{ld}): upward")
            continue
        if dst in TEST_SUPPORT:
            findings.append(f"{src} has a {kind} dependency on test-support crate {dst}")
        elif ld > ls:
            findings.append(f"{src} (L{ls}) depends on {dst} (L{ld}): upward")
    findings += [f"dependency cycle: {' -> '.join(c)}" for c in _cycles(names, edges)]
    return findings


def cargo_metadata(root: Path = ROOT) -> dict[str, Any]:
    """Run ``cargo metadata --no-deps`` in ``root`` and parse its JSON."""
    cargo = shutil.which("cargo")
    if cargo is None:
        msg = "cargo not found on PATH"
        raise RuntimeError(msg)
    out = subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [cargo, "metadata", "--format-version", "1", "--no-deps", "--offline"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    data: dict[str, Any] = json.loads(out.stdout)
    return data


def check_repo(root: Path = ROOT) -> list[str]:
    """Check the workspace at ``root``."""
    names, edges = workspace_edges(cargo_metadata(root))
    return check(names, edges)


def main() -> int:
    """Entry point; returns the process exit code."""
    names, edges = workspace_edges(cargo_metadata(ROOT))
    findings = check(names, edges)
    for (src, dst), why in sorted(EXCEPTIONS.items()):
        if any(e[0] == src and e[1] == dst for e in edges):
            print(f"note: allowed exception {src} -> {dst}: {why}")
    for f in findings:
        print(f"error: {f}", file=sys.stderr)
    print(
        f"check_layers: {len(names)} crates, {len(edges)} workspace edges, {len(findings)} error(s)"
    )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
