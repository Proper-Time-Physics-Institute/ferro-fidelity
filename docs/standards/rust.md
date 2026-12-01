<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rust standards

Adapted from FerroAstro's docs/standards/rust.md at commit 2dafac1.

- **Toolchain:** pinned in `rust-toolchain.toml` (1.99.0, the same channel as FerroAstro).
  Edition 2024, `resolver = "3"`, MSRV 1.85 declared in `[workspace.package]` and checked by the
  `msrv` job (DEP-004).
- **Formatting:** `cargo fmt --all --check` with the committed `rustfmt.toml` (STD-001).
- **Lints:** all crates set `[lints] workspace = true`; `cargo clippy ... -D warnings` (STD-002).
  Exceptions use `#[expect(lint, reason = "...")]`.
- **Safety:** `unsafe_code = "forbid"`. **Docs:** `missing_docs = "deny"` (API-001).
- **Numerics:** the float lints of NUM-001 are denied. No implicit FMA: `mul_add` only where
  written and documented; fixed summation order; no fast-math. Each function states its error
  bound and domain.
- **Portability:** L0 and L1 crates are `#![cfg_attr(not(feature = "std"), no_std)]` with a
  `libm` feature, and build for `wasm32-unknown-unknown` (DEP-003).
- **Dependencies:** `cargo deny check` with the root `deny.toml` (DEP-001, DEP-002).
- **Errors:** library code returns errors, never panics on user input; no `unwrap`.
