# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
# Provenance: adapted from FerroAstro tools/tests/test_repo_meta.py at commit
# 2dafac1931f6c7c4366ba2ed642ea177331eefd9 (github.com/Proper-Time-Physics-Institute/FerroAstro);
# FerroAstro's oracle and viewer checks dropped, ferro-fidelity's governance checks added.
"""Checks on the repository's own governance files: workflows, AGENTS.md, labels, lints, ADRs."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

import check_layers
import governance as gov
import lint_workflows

ROOT = Path(__file__).resolve().parents[2]
FORMS = ROOT / ".github" / "ISSUE_TEMPLATE"
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
# A link target with a URI scheme (https:, mailto:, ...) is not a file; it is not checked.
SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
FORM_TYPES = {"markdown", "input", "textarea", "dropdown", "checkboxes"}
ROOT_DOCS = ("AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md", "README.md", "GOVERNANCE.md")
CONSUMER_LABELS = {"consumer:ferroastro", "consumer:dss"}
# Native-library and copyleft numerical crates that deny.toml must ban (DEP-002).
BANNED_NATIVE = {"suitesparse_sys", "lapack-src", "openblas-src", "intel-mkl-src"}
BANNED_COPYLEFT = {"rug", "gmp-mpfr-sys", "GSL", "rgsl", "fftw", "fftw-sys"}
ADR_STATUSES = {"proposed", "accepted", "deprecated"}
TEMPLATE = ROOT / "docs" / "governance" / "CONTRIBUTION-STATEMENT-TEMPLATE.md"


def load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def cargo_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def workflows() -> list[Path]:
    return sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))


# Verifies: STD-006
def test_real_workflows_pass_the_workflow_lint() -> None:
    assert workflows(), "no workflow found"
    assert lint_workflows.lint_repo(ROOT) == []


# Verifies: STD-006
def test_every_job_runs_on_a_github_hosted_ubuntu_runner() -> None:
    for path in workflows():
        for job_id, job in (load_yaml(path).get("jobs") or {}).items():
            runs_on = job.get("runs-on")
            assert isinstance(runs_on, str), (path.name, job_id, runs_on)
            # ubuntu-24.04-arm: the GitHub-hosted Arm runner of the NUM-006 digest job.
            assert re.fullmatch(r"ubuntu-(?:24\.04(?:-arm)?|latest)", runs_on), (
                path.name,
                job_id,
                runs_on,
            )


# Verifies: ORG-010
@pytest.mark.parametrize("name", ROOT_DOCS)
def test_relative_links_of_the_root_docs_resolve(name: str) -> None:
    doc = ROOT / name
    targets = [
        t
        for t in LINK_RE.findall(doc.read_text(encoding="utf-8"))
        if not SCHEME_RE.match(t) and not t.startswith("#")
    ]
    broken = [t for t in targets if not (doc.parent / t.split("#", 1)[0]).exists()]
    assert broken == []


# Verifies: ORG-010
def test_agents_md_is_canonical_and_lists_the_commands() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for command in (
        "cargo fmt --all --check",
        "cargo clippy --workspace --all-targets --all-features -- -D warnings",
        "cargo nextest run --workspace",
        "cargo test --doc --workspace",
        "cargo deny check",
        'RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace',
        "uv run ruff check",
        "uv run mypy .",
        "uv run pytest",
        "trace.py --check",
        "check_layers.py",
        "reuse lint",
    ):
        assert command in text, command
    assert "@AGENTS.md" in (ROOT / "CLAUDE.md").read_text(encoding="utf-8")


# Verifies: ORG-009
def test_agents_md_carries_the_clean_room_and_consumer_contribution_rules() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    rule7 = re.search(r"^7\. \*\*Clean-room.*?(?=^\d+\. )", text, re.DOTALL | re.MULTILINE)
    assert rule7 is not None
    for word in ("GPL", "LGPL", "GSL", "Numerical Recipes", "papers"):
        assert word in rule7.group(0), word
    rule11 = re.search(r"^11\. \*\*Contributions from a consumer organisation", text, re.MULTILINE)
    assert rule11 is not None
    assert "CONTRIBUTION-STATEMENT-TEMPLATE.md" in text


# Verifies: ORG-009
def test_contribution_statement_template_names_no_organisation() -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "<ORGANISATION LEGAL NAME>" in text
    assert "Developer Certificate of Origin" in text
    assert "Apache License, Version 2.0" in text
    # The template is generic: no consumer organisation is filled in.
    assert re.search(r"\bDSS\b", text) is None


# Verifies: ORG-006
def test_labels_file_is_well_formed() -> None:
    entries = load_yaml(ROOT / ".github" / "labels.yml")
    names = [entry["name"] for entry in entries]
    assert len(names) == len(set(names))
    for entry in entries:
        assert set(entry) == {"name", "color", "description"}, entry
        assert re.fullmatch(r"[0-9a-f]{6}", entry["color"]), entry
        assert entry["description"], entry


# Verifies: ORG-006
def test_labels_used_by_forms_and_checkers_are_defined() -> None:
    defined = {entry["name"] for entry in load_yaml(ROOT / ".github" / "labels.yml")}
    used = {gov.HOLD_LABEL, gov.GOLDEN_LABEL, *CONSUMER_LABELS}
    for path in sorted(FORMS.glob("*.yml")):
        used |= set(load_yaml(path).get("labels", []))
    assert used <= defined, sorted(used - defined)


# Verifies: ORG-006
def test_issue_forms_follow_the_schema_basics() -> None:
    names = {path.name for path in FORMS.glob("*.yml")}
    assert {"bug.yml", "requirement.yml", "adr-proposal.yml"} <= names
    for path in sorted(FORMS.glob("*.yml")):
        form = load_yaml(path)
        assert form["name"], path.name
        assert form["description"], path.name
        ids = [block["id"] for block in form["body"] if "id" in block]
        assert len(ids) == len(set(ids)), path.name
        for block in form["body"]:
            assert block["type"] in FORM_TYPES, path.name
            if block["type"] != "markdown":
                assert re.fullmatch(r"[A-Za-z0-9_-]+", block["id"]), path.name
                assert block["attributes"]["label"], path.name


# Verifies: DEP-002
def test_native_and_copyleft_numerical_crates_are_banned_and_absent() -> None:
    bans = tomllib.loads((ROOT / "deny.toml").read_text(encoding="utf-8"))["bans"]
    banned = {entry["crate"] for entry in bans["deny"]}
    assert banned >= BANNED_NATIVE | BANNED_COPYLEFT
    diffsol = [entry for entry in bans["features"] if entry["crate"] == "diffsol"]
    assert len(diffsol) == 1
    assert set(diffsol[0]["deny"]) >= {"suitesparse", "sundials"}
    lock = cargo_toml(ROOT / "Cargo.lock")
    locked = {package["name"] for package in lock["package"]}
    assert locked & banned == set()


# Verifies: API-001
def test_workspace_forbids_unsafe_and_every_crate_inherits_the_lints() -> None:
    lints = cargo_toml(ROOT / "Cargo.toml")["workspace"]["lints"]
    assert lints["rust"]["unsafe_code"] == "forbid"
    assert lints["rust"]["missing_docs"] == "deny"
    assert lints["clippy"]["unwrap_used"] == "deny"
    crates = sorted((ROOT / "crates").glob("*/Cargo.toml"))
    assert crates
    for path in crates:
        assert cargo_toml(path).get("lints") == {"workspace": True}, path


# Verifies: NUM-001
def test_floating_point_lints_are_denied_workspace_wide() -> None:
    clippy = cargo_toml(ROOT / "Cargo.toml")["workspace"]["lints"]["clippy"]
    for lint in (
        "float_cmp",
        "float_cmp_const",
        "cast_precision_loss",
        "cast_possible_truncation",
        "cast_sign_loss",
        "lossy_float_literal",
    ):
        assert clippy[lint] == "deny", lint
    # An implicit FMA changes bits; suboptimal_flops stays a visible warning, never allowed.
    assert clippy["suboptimal_flops"] == "warn"


# Verifies: ORG-011
def test_adrs_are_madr_with_status_and_confirmation_and_indexed() -> None:
    adr_dir = ROOT / "docs" / "adr"
    index = (adr_dir / "README.md").read_text(encoding="utf-8")
    adrs = sorted(adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md"))
    assert adrs
    for path in adrs:
        text = path.read_text(encoding="utf-8")
        front = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
        assert front is not None, path.name
        meta = yaml.safe_load(front.group(1))
        assert meta["status"] in ADR_STATUSES, path.name
        assert re.search(r"^#{2,3} Confirmation", text, re.MULTILINE), path.name
        assert f"]({path.name})" in index, path.name


# Verifies: TST-002
def test_vector_schema_requirement_pattern_matches_the_catalogue_prefixes(
    fa_trace: Any,
) -> None:
    schema = (ROOT / "tests" / "vectors" / "schema.json").read_text(encoding="utf-8")
    pattern = "^(" + "|".join(fa_trace.PREFIXES) + ")-[0-9]{3}$"
    assert f'"pattern": "{pattern}"' in schema


# Verifies: DEP-008
def test_special_crate_depends_only_on_real_and_libm_and_has_the_real_features() -> None:
    special = cargo_toml(ROOT / "crates" / "ferro-fidelity-special" / "Cargo.toml")
    real = cargo_toml(ROOT / "crates" / "ferro-fidelity-real" / "Cargo.toml")
    deps = set(special.get("dependencies", {}))
    assert "ferro-fidelity-real" in deps
    assert deps <= {"ferro-fidelity-real", "libm"}, deps
    assert not special.get("build-dependencies")
    features = special["features"]
    assert {"std", "libm"} <= set(features)
    assert {"std", "libm"} <= set(real["features"])
    assert features["default"] == ["std"]
    real_dep = special["dependencies"]["ferro-fidelity-real"]
    assert real_dep.get("default-features") is False


def wasm32_builds() -> tuple[list[str], list[str]]:
    """The wasm32 job's ``cargo build`` commands: (std, no_std + libm)."""
    jobs = load_yaml(ROOT / ".github" / "workflows" / "ci.yml")["jobs"]
    runs = [step.get("run", "") for step in jobs["wasm32"]["steps"]]
    builds = [r for r in runs if "wasm32-unknown-unknown" in r and "cargo build" in r]
    no_std = [r for r in builds if "--no-default-features --features libm" in r]
    std = [r for r in builds if "--no-default-features" not in r]
    return std, no_std


# Verifies: DEP-003, DEP-008
def test_wasm32_job_builds_every_l0_and_l1_crate_in_both_feature_sets() -> None:
    std, no_std = wasm32_builds()
    present = {p.parent.name for p in (ROOT / "crates").glob("*/Cargo.toml")}
    for name in sorted(present):
        if check_layers.LAYERS.get(name, 99) <= 1:
            assert any(f"-p {name} " in r + " " for r in std), name
            assert any(f"-p {name} " in r + " " for r in no_std), name


# Verifies: DEP-009
def test_roots_crate_is_l2_depends_only_on_real_has_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-roots"
    roots = cargo_toml(crate / "Cargo.toml")
    real = cargo_toml(ROOT / "crates" / "ferro-fidelity-real" / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-roots"] == 2
    assert set(roots.get("dependencies", {})) == {"ferro-fidelity-real"}
    assert not roots.get("build-dependencies")
    assert roots["package"].get("publish") is False
    features = roots["features"]
    assert {"std", "libm"} <= set(features)
    assert {"std", "libm"} <= set(real["features"])
    assert features["default"] == ["std"]
    assert features["std"] == ["ferro-fidelity-real/std"]
    assert features["libm"] == ["ferro-fidelity-real/libm"]
    assert roots["dependencies"]["ferro-fidelity-real"].get("default-features") is False
    sources = sorted((crate / "src").rglob("*.rs"))
    assert sources
    for path in sources:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-roots " in r + " " for r in std)
    assert any("-p ferro-fidelity-roots " in r + " " for r in no_std)


# Verifies: DEP-010
def test_quad_crate_is_l2_depends_only_on_real_has_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-quad"
    quad = cargo_toml(crate / "Cargo.toml")
    real = cargo_toml(ROOT / "crates" / "ferro-fidelity-real" / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-quad"] == 2
    assert set(quad.get("dependencies", {})) == {"ferro-fidelity-real"}
    assert not quad.get("build-dependencies")
    assert quad["package"].get("publish") is False
    features = quad["features"]
    assert {"std", "libm"} <= set(features)
    assert {"std", "libm"} <= set(real["features"])
    assert features["default"] == ["std"]
    assert features["std"] == ["ferro-fidelity-real/std"]
    assert features["libm"] == ["ferro-fidelity-real/libm"]
    assert quad["dependencies"]["ferro-fidelity-real"].get("default-features") is False
    sources = sorted((crate / "src").rglob("*.rs"))
    assert sources
    for path in sources:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-quad " in r + " " for r in std)
    assert any("-p ferro-fidelity-quad " in r + " " for r in no_std)


# Verifies: DEP-011
def test_lsq_crate_is_l2_depends_only_on_real_has_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-lsq"
    lsq = cargo_toml(crate / "Cargo.toml")
    real = cargo_toml(ROOT / "crates" / "ferro-fidelity-real" / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-lsq"] == 2
    assert set(lsq.get("dependencies", {})) == {"ferro-fidelity-real"}
    assert not lsq.get("build-dependencies")
    assert lsq["package"].get("publish") is False
    features = lsq["features"]
    assert {"std", "libm"} <= set(features)
    assert {"std", "libm"} <= set(real["features"])
    assert features["default"] == ["std"]
    assert features["std"] == ["ferro-fidelity-real/std"]
    assert features["libm"] == ["ferro-fidelity-real/libm"]
    assert lsq["dependencies"]["ferro-fidelity-real"].get("default-features") is False
    sources = sorted((crate / "src").rglob("*.rs"))
    assert sources
    for path in sources:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-lsq " in r + " " for r in std)
    assert any("-p ferro-fidelity-lsq " in r + " " for r in no_std)


# Verifies: DEP-015
def test_ode_crate_is_l2_on_real_and_roots_has_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-ode"
    ode = cargo_toml(crate / "Cargo.toml")
    real = cargo_toml(ROOT / "crates" / "ferro-fidelity-real" / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-ode"] == 2
    deps = set(ode.get("dependencies", {}))
    # Exactly the two of the acceptance since ROADMAP 10.4 (the events, ADR-0012 E1, added
    # ferro-fidelity-roots; 10.3 checked a subset).
    assert deps == {"ferro-fidelity-real", "ferro-fidelity-roots"}
    assert not ode.get("build-dependencies")
    assert ode["package"].get("publish") is False
    features = ode["features"]
    assert {"std", "libm"} <= set(features)
    assert {"std", "libm"} <= set(real["features"])
    assert features["default"] == ["std"]
    assert features["std"][0] == "ferro-fidelity-real/std"
    assert features["libm"][0] == "ferro-fidelity-real/libm"
    assert "ferro-fidelity-roots/std" in features["std"]
    assert "ferro-fidelity-roots/libm" in features["libm"]
    for dep in deps:
        assert ode["dependencies"][dep].get("default-features") is False
    sources = sorted((crate / "src").rglob("*.rs"))
    assert sources
    for path in sources:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
        assert "unsafe" not in code, path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-ode " in r + " " for r in std)
    assert any("-p ferro-fidelity-ode " in r + " " for r in no_std)


# Verifies: DEP-013
def test_dual_crate_is_l0_on_real_only_has_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-dual"
    dual = cargo_toml(crate / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-dual"] == 0
    assert set(dual.get("dependencies", {})) == {"ferro-fidelity-real"}
    assert dual["dependencies"]["ferro-fidelity-real"].get("default-features") is False
    assert not dual.get("build-dependencies")
    assert dual["package"].get("publish") is False
    features = dual["features"]
    assert features["default"] == ["std"]
    assert features["std"] == ["ferro-fidelity-real/std"]
    assert features["libm"] == ["ferro-fidelity-real/libm"]
    sources = sorted((crate / "src").rglob("*.rs"))
    assert sources
    for path in sources:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
        assert "unsafe" not in code, path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-dual " in r + " " for r in std)
    assert any("-p ferro-fidelity-dual " in r + " " for r in no_std)


# Verifies: DEP-016
def test_fft_crate_is_l2_on_real_only_has_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-fft"
    fft = cargo_toml(crate / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-fft"] == 2
    assert set(fft.get("dependencies", {})) == {"ferro-fidelity-real"}
    assert fft["dependencies"]["ferro-fidelity-real"].get("default-features") is False
    assert not fft.get("build-dependencies")
    assert fft["package"].get("publish") is False
    features = fft["features"]
    assert features["default"] == ["std"]
    assert features["std"] == ["ferro-fidelity-real/std"]
    assert features["libm"] == ["ferro-fidelity-real/libm"]
    # ferro-fidelity-dual only as a dev-dependency of the tests (DEP-016 notes).
    assert "ferro-fidelity-dual" in fft.get("dev-dependencies", {})
    sources = sorted((crate / "src").rglob("*.rs"))
    assert sources
    for path in sources:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
        assert "unsafe" not in code, path.name
        assert not re.search(r"\.unwrap\(|\.expect\(|\bpanic!", code), path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-fft " in r + " " for r in std)
    assert any("-p ferro-fidelity-fft " in r + " " for r in no_std)


# Verifies: DEP-017
def test_rng_crate_is_l2_on_real_only_has_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-rng"
    rng = cargo_toml(crate / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-rng"] == 2
    assert set(rng.get("dependencies", {})) == {"ferro-fidelity-real"}
    assert rng["dependencies"]["ferro-fidelity-real"].get("default-features") is False
    assert not rng.get("build-dependencies")
    assert not (crate / "build.rs").exists()
    assert rng["package"].get("publish") is False
    features = rng["features"]
    assert set(features) == {"default", "std", "libm"}
    assert features["default"] == ["std"]
    assert features["std"] == ["ferro-fidelity-real/std"]
    assert features["libm"] == ["ferro-fidelity-real/libm"]
    sources = sorted((crate / "src").rglob("*.rs"))
    assert sources
    for path in sources:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
        assert "unsafe" not in code, path.name
        assert not re.search(r"\.unwrap\(|\.expect\(|\bpanic!", code), path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-rng " in r + " " for r in std)
    assert any("-p ferro-fidelity-rng " in r + " " for r in no_std)


# Verifies: DEP-012
def test_fixed_crate_is_l0_has_no_dependency_no_alloc_and_builds_for_wasm32() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-fixed"
    fixed = cargo_toml(crate / "Cargo.toml")
    real = cargo_toml(ROOT / "crates" / "ferro-fidelity-real" / "Cargo.toml")
    assert check_layers.LAYERS["ferro-fidelity-fixed"] == 0
    assert not fixed.get("dependencies")
    assert not fixed.get("build-dependencies")
    assert fixed["package"].get("publish") is False
    features = fixed["features"]
    assert {"std", "libm"} <= set(features)
    assert {"std", "libm"} <= set(real["features"])
    assert features["default"] == ["std"]
    assert features["std"] == []
    assert features["libm"] == []
    sources = sorted((crate / "src").rglob("*.rs"))
    library = [p for p in sources if p.parent == crate / "src"]
    assert library
    for path in library:
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bextern\s+crate\s+(alloc|std)\b", code), path.name
        assert "ferro_fidelity_real" not in code, path.name
    assert "#![no_std]" in (crate / "src" / "lib.rs").read_text(encoding="utf-8")
    std, no_std = wasm32_builds()
    assert any("-p ferro-fidelity-fixed " in r + " " for r in std)
    assert any("-p ferro-fidelity-fixed " in r + " " for r in no_std)


# Verifies: DEP-014
def test_oracle_crate_is_l3_with_exactly_real_fixed_and_exact_astro_float() -> None:
    crate = ROOT / "crates" / "ferro-fidelity-oracle"
    oracle = cargo_toml(crate / "Cargo.toml")
    workspace_deps = cargo_toml(ROOT / "Cargo.toml")["workspace"]["dependencies"]
    assert check_layers.LAYERS["ferro-fidelity-oracle"] == 3
    assert "ferro-fidelity-oracle" not in check_layers.TEST_SUPPORT
    deps = oracle.get("dependencies") or {}
    assert set(deps) == {"ferro-fidelity-real", "ferro-fidelity-fixed", "astro-float"}
    astro = deps["astro-float"]
    if isinstance(astro, dict) and astro.get("workspace"):
        astro = workspace_deps["astro-float"]
    version = astro if isinstance(astro, str) else astro["version"]
    assert version.startswith("="), version
    assert not oracle.get("build-dependencies")
    assert not oracle.get("target")
    assert oracle["package"].get("publish") is False
    # No crate below L3 depends on the oracle, under any dependency kind or target.
    for path in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        name = path.parent.name
        if check_layers.LAYERS.get(name, 99) >= 3:
            continue
        data = cargo_toml(path)
        tables = [data, *(data.get("target") or {}).values()]
        for table in tables:
            for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
                assert "ferro-fidelity-oracle" not in (table.get(kind) or {}), (name, kind)
    for path in sorted((crate / "src").rglob("*.rs")):
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bunsafe\b", code), path.name
