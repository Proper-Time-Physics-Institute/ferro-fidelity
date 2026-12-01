# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
# Provenance: adapted from FerroAstro tools/lint_workflows.py at commit
# 2dafac1931f6c7c4366ba2ed642ea177331eefd9 (github.com/Proper-Time-Physics-Institute/FerroAstro);
# requirement and ADR IDs renumbered for ferro-fidelity.
"""GitHub Actions hygiene checks (STD-006).

* Every third-party ``uses:`` reference is pinned to a full 40-hex commit SHA.
* No workflow uses the ``pull_request_target`` trigger.
* Every workflow declares a top-level ``permissions:`` block.
* Every job runs on a GitHub-hosted runner (allowlist, added for ferro-fidelity): each
  ``runs-on`` is a single literal label ``ubuntu-*``, ``macos-*`` or ``windows-*`` on the same
  line. Lists, ``group:``/``labels:`` mappings, expressions (``${{ ... }}``) and any other label
  fail, and no workflow may read the organisation's runner variable ``vars.CI_RUNNER``. The
  organisation's self-hosted runners must never serve this public repository.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USES_RE = re.compile(r"^\s*(?:-\s*)?uses:\s*['\"]?(?P<ref>[^\s'\"#]+)")
SHA_RE = re.compile(r"@[0-9a-f]{40}$")
RUNS_ON_RE = re.compile(r"^\s*(?:-\s*)?runs-on\s*:(?P<value>.*)$")
HOSTED_RE = re.compile(r"(?:ubuntu|macos|windows)-[A-Za-z0-9._-]+")
RUNNER_VAR_RE = re.compile(r"\bvars\s*\.\s*CI_RUNNER\b")


def lint_text(name: str, text: str) -> list[str]:
    """Return findings for one workflow file."""
    findings: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        m = USES_RE.match(line)
        if m:
            ref = m.group("ref")
            local = ref.startswith(("./", "docker://"))
            if not local and not SHA_RE.search(ref):
                findings.append(f"{name}:{n}: action {ref} is not pinned to a commit SHA")
        code = line.split("#", 1)[0]
        if re.search(r"\bpull_request_target\b", code):
            findings.append(f"{name}:{n}: pull_request_target is forbidden")
        runs_on = RUNS_ON_RE.match(code)
        if runs_on:
            label = runs_on.group("value").strip().strip("'\"")
            if not HOSTED_RE.fullmatch(label):
                findings.append(
                    f"{name}:{n}: runs-on {label!r} is not a literal GitHub-hosted label "
                    "(ubuntu-*, macos-* or windows-*)"
                )
        if RUNNER_VAR_RE.search(code):
            findings.append(f"{name}:{n}: vars.CI_RUNNER is forbidden (GitHub-hosted only)")
    if not re.search(r"^permissions:", text, re.MULTILINE):
        findings.append(f"{name}: no top-level `permissions:` block")
    return findings


def lint_repo(root: Path = ROOT) -> list[str]:
    """Lint every workflow under ``.github/workflows``."""
    findings: list[str] = []
    for path in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        findings += lint_text(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
    return findings


def main() -> int:
    """Entry point; returns the process exit code."""
    findings = lint_repo()
    for finding in findings:
        print(finding, file=sys.stderr)
    print(f"lint_workflows: {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
