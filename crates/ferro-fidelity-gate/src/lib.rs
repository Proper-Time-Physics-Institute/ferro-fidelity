// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! **Placeholder crate. Remove it in the PR that adds `ferro-fidelity-real`.**
//!
//! ferro-fidelity starts with no numerics code. This L0 crate exists only so that the CI gates
//! (fmt, clippy, nextest, doctests, rustdoc, MSRV, the wasm32 and `no_std` + `libm` builds,
//! cargo-deny, the layer check and the test-count ratchet) have something to build and run. It is
//! `publish = false` and nothing may depend on it.
//!
//! ```
//! assert_eq!(ferro_fidelity_gate::layer(), 0);
//! ```
#![cfg_attr(not(feature = "std"), no_std)]

/// The layer of this crate in the workspace layering (ADR-0001): `0`, the arithmetic layer.
///
/// `tools/check_layers.py` holds the authoritative table; this function only gives the
/// placeholder a public item to document and test.
#[must_use]
pub const fn layer() -> u8 {
    0
}
