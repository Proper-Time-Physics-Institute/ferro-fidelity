// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The one PR-tier test of the placeholder crate. It gives `cargo nextest run` and the
//! `ratchet (test count)` check a non-empty baseline (TST-005). It moves out with the crate.

/// Verifies: TST-005
#[test]
fn placeholder_crate_is_in_layer_zero() {
    assert_eq!(ferro_fidelity_gate::layer(), 0);
}
