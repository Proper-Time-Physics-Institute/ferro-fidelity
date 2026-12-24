<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity

The shared open numerics foundation of the Proper Time Physics Institute (PTPI): Rust arithmetic,
functions and algorithms whose error bounds are stated, tested against independent oracles, and
kept from getting worse.

**Status: pre-0.1.** The repository holds the governance, the CI gates and four crates:

| Crate | Layer | Contents |
|---|---|---|
| `ferro-fidelity-real` | L0 | The `Real` trait with f64, double-double and nightly-only f128 backends; error-free transformations; Neumaier compensated summation. Error bounds pre-registered in `tests/vectors/real-backends.toml` and property-tested against astro-float. |
| `ferro-fidelity-special` | L1 | Special functions with stated, tested bounds in f64 and double-double; so far Carlson's R_F, R_C, R_D, R_J (ADR-0008, NUM-007). Bounds pre-registered in `tests/vectors/special-functions.toml`, checked against mpmath golden tables and astro-float. |
| `ferro-fidelity-roots` | L2 | Generic root finding over `Real`; so far bisection, TOMS 748 (the default `find_root`), Brent's method and safeguarded Newton on a bracket (ADR-0009, ROADMAP 5.2-5.5), returning the bracket, residual, evaluations and reason it stopped under a cap justified by its guaranteed bound. Bounds pre-registered in `tests/vectors/root-finding.toml`, checked against closed-form roots and an mpmath golden table. |
| `ferro-fidelity-quad` | L2 | Quadrature over `Real`; so far the result, option and closure types (ADR-0010), Gauss–Legendre nodes and weights computed at run time by Newton's method on P_n for any n, the fixed Gauss–Legendre rule, and the Gauss–Kronrod pairs G7K15 to G30K61 as committed double-word tables (ROADMAP 6.2). Bounds pre-registered in `tests/vectors/quadrature.toml`, checked against mpmath golden tables of the nodes and weights and against closed forms. |

`ferro-fidelity-real` was moved here from FerroAstro with its history
([move plan](docs/governance/MOVE-PLAN-ferroastro-real.md)).

## Layers

| Layer | Contents | Crates (present in bold; others planned) |
|---|---|---|
| **L0 arithmetic** | `Real` trait with f64, double-double and nightly f128; error-free transformations; compensated summation; the dual-number `Real` backend `Dual<R, N>` (ADR-0013). Separately, fixed-point `Fixed<I, F>` types with explicit rounding modes, saturating, wrapping and checked operations and exact widening multiply, behind their own trait (fixed point does not implement `Real`). | **`ferro-fidelity-real`**, **`-fixed`**, **`-dual`** |
| **L1 functions** | Special functions with stated, tested error bounds (erf, Φ, Γ, elliptic integrals); elementary functions that are `Real` methods stay in L0 ([ADR-0008](docs/adr/0008-elementary-and-special-functions.md)). | **`ferro-fidelity-special`** |
| **L2 algorithms** | Generic root finding, quadrature, least squares and small dense linear algebra, ODE solvers, FFT, counter-based RNG. | **`ferro-fidelity-roots`**, **`-quad`**, **`-lsq`**, **`-ode`**, **`-fft`**, `-rng` |
| **Tooling** | Test vectors with provenance, the ratchet, a high-precision oracle. | **`ferro-fidelity-oracle`**, `-vectors`, `tools/` |

A crate depends only on crates in its own or lower layers, never upward, and the graph has no
cycle; `tools/check_layers.py` enforces it. Out of scope: astrodynamics, Taylor jets and integrators, Kepler solvers, the
Park-2017 precession estimator; consumer-specific kernels and product code stay in the consumer's own repositories
([ADR-0001](docs/adr/0001-charter-scope-and-layering.md)). The roadmap is in
[docs/governance/ROADMAP.md](docs/governance/ROADMAP.md). Package A, elementary and special
functions ([ADR-0008](docs/adr/0008-elementary-and-special-functions.md), proposed), is complete,
including the f64 benchmark decision of ROADMAP 4.1b; its bounds are pre-registered in
`tests/vectors/elementary-functions.toml` and `tests/vectors/special-functions.toml`.

Current work is package B, generic root finding in L2 (`ferro-fidelity-roots`: TOMS 748 by default, bisection,
Brent and safeguarded Newton, each reporting the bracket, residual and reason it stopped), is
designed in [ADR-0009](docs/adr/0009-root-finding.md) (proposed) with its vectors pre-registered in
`tests/vectors/root-finding.toml`, on FerroAstro's consumer requirement (issue #13). The crate,
bisection, TOMS 748, Brent and safeguarded Newton have landed (ROADMAP 5.2-5.5), with the ROOTS
digest set (5.6).

Next is package C, quadrature in L2 (`ferro-fidelity-quad`: Gauss–Legendre and Gauss–Kronrod
rules, a globally adaptive Gauss–Kronrod driver and tanh–sinh for endpoint singularities, each
reporting the value, error estimate, evaluations and reason it stopped), designed in
[ADR-0010](docs/adr/0010-quadrature.md) (proposed) with its vectors pre-registered in
`tests/vectors/quadrature.toml`, on FerroAstro's consumer requirement (issue #21). The node-table
generator (ROADMAP 6.1) and the crate with its result types, the run-time Gauss–Legendre rule and
the committed Gauss–Kronrod tables (6.2) have landed; the adaptive driver (6.3) and tanh–sinh
(6.4) follow.

Package D, dense least squares in L2 (`ferro-fidelity-lsq`: weighted least squares by Householder
QR with column pivoting, rank and condition reporting, covariance, Cholesky and a small symmetric
eigen-solver, each result with a status), is designed in
[ADR-0011](docs/adr/0011-least-squares.md) (proposed) with its vectors pre-registered in
`tests/vectors/least-squares.toml`, on FerroAstro's consumer requirement (issue #32). The generator
(ROADMAP 7.1), the vectors (7.2), the crate with Cholesky, its solve and the Hager–Higham
condition estimate (7.3), the least-squares solver with column pivoting, diagonal weights and
rank reporting (7.4), and the parameter covariance and the whitening by the Cholesky factor of a
full observation covariance (7.5) have landed; the eigen-solver (7.6) follows.

Step 10, generic ODE solvers in L2 (`ferro-fidelity-ode`: DOPRI5 and DOP853 with error control,
each run reporting where and why it stopped), is designed in
[ADR-0012](docs/adr/0012-generic-ode-solvers.md) (proposed) with its vectors pre-registered in
`tests/vectors/ode.toml`, on FerroAstro's milestone M5. The generator (ROADMAP 10.1), the vectors
(10.2) and the crate with both methods, the controller and the committed coefficient table (10.3)
have landed; dense output, events, sensitivities and checkpoints (10.4) follow.

## Consumers

- **FerroAstro**, PTPI's public Apache-2.0 astrodynamics workspace.
- **A closed downstream** of a consumer organisation (DSS).

Consumers file requirements as issues labelled `consumer:ferroastro` or `consumer:dss`, in
mathematical terms only. Until 0.1.0 they pin a git commit; after it, crates are published on
crates.io under semver, and breaking changes need an ADR
([ADR-0006](docs/adr/0006-versioning-pinning-and-deprecation-shims.md)).

## Rules in brief

Apache-2.0; DCO sign-off; FOSS-only, permissive dependencies checked by cargo-deny; `unsafe`
forbidden; edition 2024 with MSRV 1.85 checked in CI; L0 and L1 are `no_std` with `libm` and
build for wasm32; expected values come from pre-registered test vectors with provenance; tests
cite requirements; clean-room work from papers and permissive references only. The full list is
in [AGENTS.md](AGENTS.md); how to contribute is in [CONTRIBUTING.md](CONTRIBUTING.md), and who
decides is in [GOVERNANCE.md](GOVERNANCE.md).

## Licence

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
