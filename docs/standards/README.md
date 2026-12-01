<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Engineering standards

| Standard | Scope | Enforced by |
|---|---|---|
| [rust.md](rust.md) | All Rust crates | rustfmt, clippy (`-D warnings`), cargo-deny, MSRV job, rustdoc `-D warnings`, wasm32 job |
| [python.md](python.md) | `tools/` | ruff check, ruff format, mypy strict, pytest, licence guard |
| [testing.md](testing.md) | Tests, golden vectors, traceability | nextest, schema check, `trace.py`, ratchet, CODEOWNERS |

Requirements: STD, DEP, TST, API and NUM in [docs/requirements](../requirements/README.md).
