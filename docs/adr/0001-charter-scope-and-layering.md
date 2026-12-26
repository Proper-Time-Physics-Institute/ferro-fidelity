---
status: proposed
date: 2026-11-30
decision-makers: PTPI founder (scope, name, licence); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Charter, scope and layering

## Context and Problem Statement
FerroAstro (public, Apache-2.0 astrodynamics) and a closed downstream of a consumer organisation
need the same underlying mathematics: high-precision floating point, fixed point as plain
mathematics, elementary and special functions with known error, generic algorithms, and evidence
that error bounds never get worse. Neither consumer should own the other's scope. The design was
proposed and reviewed in a design review (draft, review, revision 2 of 2026-11-23); the founder
chose the name, the licence and the go-ahead.

## Decision Drivers
* One owner of each piece of mathematics, with stated and tested error bounds.
* A dependency direction that keeps the low layers small and portable (no_std, wasm32).
* Consumers cannot push product-specific code or knowledge into a public repository.
* Growth only on demand, so maintenance stays bounded.

## Decision Outcome
**Name and home.** `ferro-fidelity`, repository `Proper-Time-Physics-Institute/ferro-fidelity`,
public, Apache-2.0. Crates are named `ferro-fidelity-<part>`.

**Layers** (enforced by `tools/check_layers.py`, DEP-005):

| Layer | Contents | Planned crates |
|---|---|---|
| L0 arithmetic | `Real` trait with f64, double-double and nightly f128 backends (ADR-0002); error-free transformations; compensated summation. Separately, fixed-point `Fixed<I, F>` types (signed and unsigned) with explicit rounding modes, saturating, wrapping and checked operations and exact widening multiply, behind their own trait (ADR-0007). A dual-number `Real` backend (first-order forward-mode derivatives; ADR-0013, amendment 2026-12-13). | `ferro-fidelity-real` (present), `ferro-fidelity-fixed`, `ferro-fidelity-dual` |
| L1 functions | Elementary and special functions, each with a stated error bound tested against an independent oracle. | `ferro-fidelity-special` |
| L2 algorithms | Generic bracketing and safeguarded root finding; quadrature (Gauss–Legendre/Kronrod, tanh–sinh); weighted least squares, covariance and small dense linear algebra; FFT with a stated reproducibility contract (fixed summation order, no implicit FMA); counter-based RNG (Philox/Threefry class, from Salmon et al. 2011 with its known-answer vectors); generic ODE solvers with variational augmentation (amendment 2026-12-13, ADR-0012). | `ferro-fidelity-roots`, `-quad`, `-lsq`, `-fft`, `-rng`, `-ode` |
| L3 tooling | Test-vector harness with provenance (ADR-0003); the high-precision oracle, which evaluates an L1 function or a user-supplied fixed-point kernel in higher precision and reports the error in ulps or LSBs. The ratchet and trace tooling live in `tools/`. | `ferro-fidelity-oracle`, `ferro-fidelity-vectors` (test support) |

A dependency (normal, build or dev) points to the same or a lower layer, never upward: L0
depends only on L0, L1 on L0 and L1, L2 on L0, L1 and L2. Same-layer dependencies are allowed
(maintainer decision of 2026-11-30, which replaced the stricter first draft); the dependency graph must have no cycle, within a
layer as across layers. The planned crate names are pre-placed in
`LAYERS`; placing a name creates nothing.

**Out of scope**: astrodynamics (frames, time, ephemerides, propagation); Taylor jets and
astrodynamics-specific integrators (FerroAstro solvers package E; see the amendment of 2026-12-13
below: generic ODE solvers are in scope at L2); Kepler solvers; the Park-2017 precession estimator;
consumer-specific kernels and product code stay in the consumer's own repositories.

**Growth rules.** A new crate or a new layer needs an ADR. L1 and L2 grow only on requirements
filed by consumers as issues labelled `consumer:ferroastro` or `consumer:dss`, stated in
mathematical terms only. No crate is added without a requirement and a pre-registered vector file.

**Rules kept from FerroAstro**: Apache-2.0, DCO, cargo-deny with permissive FOSS licences only,
`unsafe` forbidden, edition 2024, MSRV 1.85 checked in CI, no_std + libm for L0 and L1, wasm32
builds, pre-registered test vectors with provenance, no bare literals in tests, requirement
citations, evidence-gated merges (ADR-0005). The clean-room rule is widened and a
consumer-contribution rule is added (ADR-0004).

**Bootstrap.** Until `ferro-fidelity-real` arrived, one placeholder L0 crate,
`ferro-fidelity-gate` (`publish = false`, no numerics), gave the CI gates something to build and
held the one PR-tier Rust test (TST-005). It was removed in the PR that added
`ferro-fidelity-real`, whose tests now cite TST-005.

### Consequences
* Good: each piece of mathematics has one home; the low layers stay portable; consumers depend on
  the foundation, never on each other.
* Good: requirements in mathematical terms make the public record safe to read.
* Bad: same-layer dependencies (allowed since the maintainer decision of 2026-11-30) can couple crates of one layer; the
  cycle check keeps the graph acyclic, and review keeps such edges few.
* Bad: a third repository to maintain; mitigated by growing only on filed requirements.

### Confirmation
`tools/check_layers.py` (run by `trace.py --check` and in the `python` job; DEP-005) fails on a
crate without a layer and on any upward or cyclic dependency. That a new crate or layer
comes with an ADR, a requirement and a vector file is checked by review: `tools/check_layers.py`,
`docs/adr/` and `tests/vectors/` are on the meta surface (ORG-008, ORG-011).

## Amendment 2026-12-13: generic ODE solvers at L2
Founder decision of 2026-12-13 (questionnaire on FerroAstro PR #84, FerroAstro ADR-0020). The
exclusion "Taylor jets and integrators (FerroAstro solvers package E)" above is read as covering
only **astrodynamics-specific integrators and Taylor jets**: IAS15, Gauss–Legendre IRK16 as
FerroAstro uses it for N-body runs, the fixed-step Adams–Bashforth–Moulton integrator of its
ephemeris mode, Wisdom–Holman and other symplectic N-body maps, the Taylor-series integrator and
its jets, and every force model. These stay with their consumers.

**In scope at L2**: generic solvers for initial-value problems y′ = f(t, y) stated in mathematical
terms. That means explicit Runge–Kutta pairs with error control and dense output, extrapolation
methods, multistep methods and, later, stiff methods. It also covers the generic variational
(forward-sensitivity) augmentation of such a problem, from a caller-supplied Jacobian. Planned
crate: `ferro-fidelity-ode` (L2), designed in [ADR-0012](0012-generic-ode-solvers.md); ROADMAP
step 10. The growth rule is unchanged: each method lands with a requirement and a pre-registered
vector file. FerroAstro's milestone M5 depends on the first methods (FerroAstro ADR-0020).

## Amendment 2026-12-13: dual-number `Real` backend at L0
Founder decision 2026-12-13, recorded in the maintainer session's questionnaire, recorded as
D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716). L0 gains a dual-number `Real` backend,
`ferro-fidelity-dual`, designed in [ADR-0013](0013-dual-number-real-backend.md); ROADMAP step 11.
First-order dual numbers (value plus N first derivatives, εᵢεⱼ = 0) are not Taylor jets: the
exclusion of Taylor jets above, as read by the ODE amendment, still covers higher-order
truncated Taylor arithmetic and the Taylor-series integrator, which stay with their consumers.

## More Information
* Roadmap from FerroAstro's solvers proposal packages A–D: `docs/governance/ROADMAP.md`.

## Amendment 2026-12-24 (proposed with ADR-0019): interpolation at L2
Founder decision of 2026-12-23 (interpolation first, for FerroAstro's Orekit port lane, FerroAstro
ADR-0021 §7). **In scope at L2**: generic interpolation stated in mathematical terms: polynomial
evaluation with derivatives, barycentric Lagrange, confluent Hermite, cubic splines and bilinear
interpolation on rectilinear grids. Planned crate: `ferro-fidelity-interp` (L2), designed in
[ADR-0019](0019-interpolation.md); ROADMAP step 13. The growth rule is unchanged: FerroAstro files
the requirement as a `consumer:ferroastro` issue, and each method lands with a requirement and a
pre-registered vector file. This amendment takes effect with ADR-0019.
