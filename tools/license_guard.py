# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
# Provenance: adapted from FerroAstro tools/license_guard.py at commit
# 2dafac1931f6c7c4366ba2ed642ea177331eefd9 (github.com/Proper-Time-Physics-Institute/FerroAstro);
# requirement and ADR IDs renumbered for ferro-fidelity.
"""Licence guard for the ``tools/`` uv environment (DEP-006).

Fails when any distribution installed in the current environment (the one ``uv sync --locked``
built) declares a GPL, LGPL or AGPL licence. Installed distribution metadata is read with the
standard library only (``importlib.metadata``), so the guard needs no third-party package.

There are no exemptions: the REUSE command-line tool (GPL-3.0-or-later in part) is not in the
locked environment; CI installs it separately with ``uv tool install`` and only runs it.
:data:`EXEMPT` stays as the place to record an exemption, with its reason, if one is ever granted
by an ADR.

Usage::

    uv run python license_guard.py          # CI gate; exit 1 on any finding
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from importlib import metadata

# A copyleft licence the project forbids: GPL, LGPL, AGPL (any version), by SPDX id or by name.
COPYLEFT_RE = re.compile(
    r"\b(?:A|L)?GPL(?:[-\s]?v?\d(?:\.\d)?)?\b"
    r"|GNU\s+(?:Affero\s+|Lesser\s+|Library\s+)?General\s+Public\s+Licen[sc]e",
    re.IGNORECASE,
)

# Distribution names (PEP 503 normalised) exempt from the guard, each with its reason. None.
EXEMPT: dict[str, str] = {}


def normalise(name: str) -> str:
    """Return the PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def license_strings(md: metadata.PackageMetadata) -> list[str]:
    """Collect every licence declaration in one distribution's metadata."""
    out = [*(md.get_all("License-Expression") or []), *(md.get_all("License") or [])]
    out += [c for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    return [s for s in out if s]


def find_violations(
    dists: Iterable[metadata.Distribution],
    exempt: dict[str, str] | None = None,
) -> list[str]:
    """Return one finding per distribution that declares a GPL/LGPL/AGPL licence."""
    exempt = EXEMPT if exempt is None else exempt
    findings: list[str] = []
    for dist in dists:
        name = normalise(dist.metadata["Name"] or "")
        hits = [s for s in license_strings(dist.metadata) if COPYLEFT_RE.search(s)]
        if hits and name not in exempt:
            findings.append(f"{name}: copyleft licence declared: {hits[0][:80]!r} (DEP-006)")
    return sorted(findings)


def main() -> int:
    """Scan the current environment; print findings and return the exit code."""
    findings = find_violations(metadata.distributions())
    for f in findings:
        print(f"license_guard: {f}", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
