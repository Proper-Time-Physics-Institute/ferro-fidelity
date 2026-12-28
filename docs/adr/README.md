<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Architecture Decision Records

Format: [MADR 4.0.0](https://adr.github.io/madr/), recorded in `NNNN-title-with-dashes.md`.
Statuses: `proposed`, `accepted`, `deprecated` (or "superseded by NNNN"). Every ADR names its
**Confirmation**: the CI check or test that enforces the decision, or that review does. The
maintainer accepts an ADR by merging it with `status: accepted`.

| ADR | Title | Status |
|---|---|---|
| [0000](0000-use-madr.md) | Use MADR for decisions | proposed |
| [0001](0001-charter-scope-and-layering.md) | Charter, scope and layering (amended 2026-12-13: generic ODE solvers at L2; dual-number backend at L0) | proposed |
| [0002](0002-real-scalar-and-precision-modes.md) | `Real` scalar trait and precision modes (from FerroAstro ADR-0002; amended 2026-12-13 for backends with derivative parts) | proposed |
| [0003](0003-test-vector-provenance-format.md) | Test-vector provenance format (from FerroAstro ADR-0004) | proposed |
| [0004](0004-clean-room-and-consumer-contributions.md) | Clean-room rule and consumer-contribution rule | proposed |
| [0005](0005-evidence-gated-merges-and-ratchet.md) | Evidence-gated merges and the ratchet (from FerroAstro ADR-0015) | proposed |
| [0006](0006-versioning-pinning-and-deprecation-shims.md) | Versioning, pinning and the deprecation-shim policy | proposed |
| [0007](0007-fixed-point-separate-from-real.md) | Fixed point is a separate trait from `Real` | proposed |
| [0008](0008-elementary-and-special-functions.md) | Elementary and special functions | proposed |
| [0009](0009-root-finding.md) | Generic root finding | proposed |
| [0010](0010-quadrature.md) | Quadrature | proposed |
| [0011](0011-least-squares.md) | Dense least squares, Cholesky and a small symmetric eigen-solver | proposed |
| [0012](0012-generic-ode-solvers.md) | Generic ODE solvers | proposed |
| [0013](0013-dual-number-real-backend.md) | Dual-number `Real` backend | proposed |
| [0014](0014-high-precision-oracle.md) | The high-precision oracle | proposed |
| [0015](0015-fft.md) | Fast Fourier transform | proposed |
| [0016](0016-random-numbers.md) | Random numbers | proposed |
| [0017](0017-rng-statistical-battery.md) | An in-house statistical test battery for the random-number crate | proposed |
| [0018](0018-vector-harness.md) | The shared vector harness | proposed |
| [0019](0019-interpolation.md) | Interpolation | proposed |
| [0020](0020-vectors-and-rotations.md) | 3D vectors and rotations | proposed |
| [0021](0021-formal-verification-pilot.md) | A formal-verification pilot: Kani, Verus and Lean | proposed |
