<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Python standards (tooling only)

Python is used only for tooling under `tools/`, a **uv** project with a committed `uv.lock`
(adapted from FerroAstro's docs/standards/python.md at commit 2dafac1).

| Gate | Command |
|---|---|
| Lint | `uv run ruff check` |
| Format | `uv run ruff format --check` |
| Types | `uv run mypy .` (strict) |
| Tests | `uv run pytest` |
| Licences | `uv run python license_guard.py` (DEP-006) |

The rule set lives in [`tools/pyproject.toml`](../../tools/pyproject.toml). `subprocess` calls take
fixed argument lists, never `shell=True`.
