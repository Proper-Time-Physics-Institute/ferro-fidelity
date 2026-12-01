# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
# Provenance: adapted from FerroAstro tools/tests/test_check_layers.py at commit
# 2dafac1931f6c7c4366ba2ed642ea177331eefd9 (github.com/Proper-Time-Physics-Institute/FerroAstro);
# crate names and layers replaced by ferro-fidelity's (ADR-0001).
"""Tests for the crate layering check (DEP-005, ADR-0001)."""

from __future__ import annotations

import shutil
from typing import Any

import pytest

import check_layers

Deps = dict[str, list[tuple[str, str | None]]]


def _meta(deps: Deps) -> dict[str, Any]:
    """Synthetic ``cargo metadata`` output: crate -> [(dependency, kind)]."""
    packages = [
        {
            "id": f"{name} 0.0.0",
            "name": name,
            "dependencies": [{"name": d, "kind": k, "rename": None} for d, k in ds],
        }
        for name, ds in deps.items()
    ]
    return {"workspace_members": [p["id"] for p in packages], "packages": packages}


def _findings(deps: Deps) -> list[str]:
    names, edges = check_layers.workspace_edges(_meta(deps))
    return check_layers.check(names, edges, exceptions={})


GOOD: Deps = {
    "ferro-fidelity-real": [("libm", None)],
    "ferro-fidelity-fixed": [],
    "ferro-fidelity-special": [("ferro-fidelity-real", None)],
    "ferro-fidelity-vectors": [],
    "ferro-fidelity-quad": [
        ("ferro-fidelity-real", None),
        ("ferro-fidelity-special", None),
        ("ferro-fidelity-vectors", "dev"),
    ],
    "ferro-fidelity-oracle": [("ferro-fidelity-real", None), ("ferro-fidelity-special", None)],
}


# Verifies: DEP-005
def test_clean_graph_passes() -> None:
    assert _findings(GOOD) == []


# Verifies: DEP-005
def test_same_layer_dependency_passes() -> None:
    # Maintainer decision of 2026-11-30: same-layer dependencies are allowed.
    deps = dict(GOOD)
    deps["ferro-fidelity-fixed"] = [("ferro-fidelity-real", None)]
    deps["ferro-fidelity-roots"] = [("ferro-fidelity-real", None)]
    deps["ferro-fidelity-quad"] = [*GOOD["ferro-fidelity-quad"], ("ferro-fidelity-roots", None)]
    deps["ferro-fidelity-lsq"] = [("ferro-fidelity-quad", "dev")]
    assert _findings(deps) == []


# Verifies: DEP-005
def test_same_layer_cycle_fails() -> None:
    deps = dict(GOOD)
    deps["ferro-fidelity-roots"] = [("ferro-fidelity-quad", None)]
    deps["ferro-fidelity-quad"] = [("ferro-fidelity-roots", None)]
    found = _findings(deps)
    assert any(f.startswith("dependency cycle") for f in found)
    assert not any("upward" in f for f in found)
    dev_cycle = dict(GOOD)
    dev_cycle["ferro-fidelity-real"] = [("ferro-fidelity-fixed", "dev")]
    dev_cycle["ferro-fidelity-fixed"] = [("ferro-fidelity-real", None)]
    assert any(f.startswith("dependency cycle") for f in _findings(dev_cycle))


# Verifies: DEP-005
def test_upward_dependency_fails() -> None:
    deps = dict(GOOD)
    deps["ferro-fidelity-special"] = [("ferro-fidelity-real", None), ("ferro-fidelity-quad", None)]
    found = _findings(deps)
    upward = "ferro-fidelity-special (L1) depends on ferro-fidelity-quad (L2): upward"
    assert any(upward in f for f in found)
    assert any(f.startswith("dependency cycle") for f in found)


# Verifies: DEP-005
def test_upward_dev_dependency_fails() -> None:
    deps = dict(GOOD)
    deps["ferro-fidelity-special"] = [
        ("ferro-fidelity-real", None),
        ("ferro-fidelity-oracle", "dev"),
    ]
    found = _findings(deps)
    assert any(
        "ferro-fidelity-special (L1) dev-depends on ferro-fidelity-oracle (L3): upward" in f
        for f in found
    )


# Verifies: DEP-005
def test_test_support_runtime_use_fails() -> None:
    deps = dict(GOOD)
    deps["ferro-fidelity-oracle"] = [("ferro-fidelity-vectors", None)]
    assert any("test-support crate ferro-fidelity-vectors" in f for f in _findings(deps))


# Verifies: DEP-005
def test_self_dev_dependency_is_not_an_edge_but_self_runtime_cycle_is() -> None:
    assert _findings({"ferro-fidelity-real": [("ferro-fidelity-real", "dev")]}) == []
    found = _findings({"ferro-fidelity-real": [("ferro-fidelity-real", None)]})
    assert any("cycle" in f for f in found)


# Verifies: DEP-005
def test_unplaced_crate_fails() -> None:
    deps = dict(GOOD)
    deps["ferro-fidelity-newthing"] = [("ferro-fidelity-real", None)]
    assert any("ferro-fidelity-newthing: no layer" in f for f in _findings(deps))


# Verifies: DEP-005
@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")
def test_workspace_obeys_layers() -> None:
    assert check_layers.check_repo() == []
