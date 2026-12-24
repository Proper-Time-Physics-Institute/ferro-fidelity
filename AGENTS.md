<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AGENTS.md

Canonical instructions for AI coding agents (and humans) working on ferro-fidelity. Crate-level
`AGENTS.md` files may add local conventions; the nearest file wins. Adapted from FerroAstro's
AGENTS.md at commit 2dafac1.

## Project in one paragraph
ferro-fidelity is the shared open numerics foundation of the Proper Time Physics Institute: an
Apache-2.0 Rust workspace of arithmetic (L0), elementary and special functions with stated, tested
error bounds (L1) and generic algorithms (L2), plus the tooling that keeps those bounds honest
(pre-registered test vectors with provenance, a ratchet, a high-precision oracle). Its consumers
are FerroAstro and a closed downstream; neither owns it. Scope and layering:
[ADR-0001](docs/adr/0001-charter-scope-and-layering.md).

## Status
Pre-0.1. Eleven crates: `ferro-fidelity-real` (L0: the `Real` trait with f64, double-double
and nightly f128 backends, error-free transformations, compensated summation), imported with its
history from FerroAstro ([move plan](docs/governance/MOVE-PLAN-ferroastro-real.md)), `ferro-fidelity-fixed` (L0: signed and unsigned Q formats of up to 64 bits behind their own `FixedPoint` trait, ADR-0007, ROADMAP step 2), and
`ferro-fidelity-special` (L1: special functions; so far Carlson's R_F, R_C, R_D, R_J, Legendre's K, E, F, E(φ, k), Π, erf, erfc, Φ, Φ⁻¹, and ln Γ, Γ, ADR-0008; package A is complete, including the f64 benchmark decision of ROADMAP 4.1b), `ferro-fidelity-roots` (L2: generic root finding, ADR-0009; so far the result types, options and bisection of ROADMAP 5.2, TOMS 748, the default `find_root`, of ROADMAP 5.3, Brent's method of ROADMAP 5.4, safeguarded Newton on a bracket of ROADMAP 5.5, and the digest set ROOTS of ROADMAP 5.6; step 5 is complete), `ferro-fidelity-quad` (L2: quadrature, ADR-0010; so far the result, option and closure types, run-time Gauss–Legendre nodes and the fixed Gauss–Legendre rule, and the committed Gauss–Kronrod tables of ROADMAP 6.2, the Gauss–Kronrod rule and globally adaptive driver of ROADMAP 6.3, tanh–sinh with level refinement of ROADMAP 6.4, and the digest set QUAD of ROADMAP 6.6), `ferro-fidelity-lsq` (L2: dense least squares, Cholesky and a small symmetric eigen-solver, ADR-0011; so far Cholesky, its solve and the Hager–Higham condition estimate, with the result, status, option and workspace types of the least-squares and eigen solvers, of ROADMAP 7.3, the least-squares solver by Householder QR with column pivoting, diagonal weights with row sorting, rank, status and residuals of ROADMAP 7.4, the unscaled parameter covariance and the whitening by the Cholesky factor of a full observation covariance V of ROADMAP 7.5, the cyclic Jacobi symmetric eigen-solver of ROADMAP 7.6, and the digest set LSQ of ROADMAP 7.7; step 7 is complete), `ferro-fidelity-ode` (L2: generic ODE solvers, ADR-0012; so far DOPRI5 and DOP853 with the scaled RMS error norm, the step-size controller in f64, HNW I's starting step and a fixed-step mode, the committed coefficient table, and the result, termination, option, tolerance, observer and workspace types, of ROADMAP 10.3; the continuous extensions, output times and events located with `ferro-fidelity-roots`, the variational augmentation and checkpoints of ROADMAP 10.4; and the digest set ODE with the invariance, resume, controller and FMA-site checks of ROADMAP 10.5; step 10 is complete), `ferro-fidelity-dual` (L0: the dual-number `Real` backend `Dual<R, N>` of ADR-0013; so far the type, every derivative rule with zero-direction terms skipped, the conventions at non-differentiable points and the chunked Jacobian helper of ROADMAP 11.3, values bit-identical to the base backend; and the digest set DUAL of ROADMAP 11.4; step 11 is complete), `ferro-fidelity-fft` (L2: the fast Fourier transform of ADR-0015; so far radix-2 for n = 2^k and Bluestein for every other n, directly generated twiddles and chirps, caller plan and work slices, the no-overflow input limit and no FMA, of ROADMAP 8.3; and the digest set FFT of ROADMAP 8.4), `ferro-fidelity-rng` (L2: counter-based random numbers, ADR-0016; so far Philox4x64-10, the direct and `SplitMix64`-derived keys, caller-owned streams positioned in O(1), exact uniforms on [0, 1), (0, 1] and (0, 1), unbiased integers in [0, s) by Lemire's method and Box–Muller normal variates with stated bounds, of ROADMAP 9.3; and the digest set RNG of ROADMAP 9.4; step 9 is complete; not cryptographic), and `ferro-fidelity-oracle` (L3 tooling: the high-precision oracle of ADR-0014, ROADMAP step 3; error measures in ulps, u² and LSBs with every edge case defined, report-only sweeps, astro-float as its reference arithmetic cross-checked against exact rationals, and the compile-time check that fixed point is not `Real`; it uses std and is not built for wasm32). Every ADR is
`proposed` and every requirement `draft`.

## Commands (all must pass before a PR)
```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo nextest run --workspace && cargo test --doc --workspace
cargo deny check
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
cargo build -p ferro-fidelity-real -p ferro-fidelity-fixed -p ferro-fidelity-special -p ferro-fidelity-roots -p ferro-fidelity-quad -p ferro-fidelity-lsq -p ferro-fidelity-ode -p ferro-fidelity-dual -p ferro-fidelity-fft -p ferro-fidelity-rng --target wasm32-unknown-unknown
cargo build -p ferro-fidelity-real -p ferro-fidelity-fixed -p ferro-fidelity-special -p ferro-fidelity-roots -p ferro-fidelity-quad -p ferro-fidelity-lsq -p ferro-fidelity-ode -p ferro-fidelity-dual -p ferro-fidelity-fft -p ferro-fidelity-rng --no-default-features --features libm --target wasm32-unknown-unknown
(cd tools && uv run ruff check && uv run ruff format --check && uv run mypy .)
(cd tools && uv run pytest)
(cd tools && uv run python -m vectors_gen check ../tests/vectors/golden/gauss_legendre.csv)
(cd tools && uv run python check_layers.py)
(cd tools && uv run python trace.py --check)
reuse lint
```
CI runs these in `.github/workflows/ci.yml`, plus the MSRV build on Rust 1.85 and the f128 test on
a pinned nightly (`cargo +nightly-2026-10-15 nextest run -p ferro-fidelity-real --features f128`),
and, informational (not a required check), ferro-fidelity-rng's f128 rows on f128 values on the
same nightly (`RUSTFLAGS="--cfg ff_rng_f128" cargo +nightly-2026-10-15 nextest run -p
ferro-fidelity-rng --features ferro-fidelity-real/f128 -E 'binary(num042_f128_values)'`), on
GitHub-hosted runners only.

## Rules
1. **No bare numeric literals in tests.** Load expected values by `id` from `tests/vectors/*.toml`,
   each with source, citation, tolerance and rationale (ADR-0003). Vectors are pre-registered:
   committed before the code they test. Never edit a golden value or tolerance without updating
   its provenance; such PRs need the `golden-change` label (TST-001, TST-002, TST-003).
2. **Cite requirements.** Tests carry `/// Verifies: NUM-001` (Rust) or `# Verifies: NUM-001`
   (Python). Requirement IDs live in [docs/requirements/](docs/requirements/).
3. **State the error bound.** Every L1 function and L2 algorithm states its error bound (ulps for
   floating point, LSBs for fixed point) and its domain, and a test checks the bound against an
   independent oracle. Fixed-point types never implement `Real` (ADR-0007).
4. **Respect the layers.** A crate depends only on crates in its own or lower layers, never
   upward, and without cycles (`tools/check_layers.py`). A new crate or layer needs an ADR, a requirement and a vector file.
5. **No `unsafe`**, no `unwrap` in library code, no panics on user input. L0 and L1 crates are
   `no_std` with a `libm` feature and build for wasm32.
6. **Dependencies:** run `cargo deny check`. FOSS, permissive licences only. Never add GPL, LGPL
   or AGPL crates or native numerical libraries (BLAS/LAPACK, GSL, FFTW, GMP/MPFR). Do not vendor
   and modify MPL files.
7. **Clean-room:** do not read GPL, LGPL or non-free numerical source when implementing anything
   here: for example GSL, Numerical Recipes, GPL or LGPL libm, FFT or multiprecision code. Work
   from papers and permissively licensed references (MIT, BSD, Apache-2.0), and name them in the
   PR. This widens FerroAstro's rule 7, which covers REBOUND, REBOUNDx, ASSIST and Swiftest
   (ADR-0004).
8. **Out of scope:** astrodynamics, Taylor jets and astrodynamics-specific integrators, Kepler
   solvers, the Park-2017 precession estimator stay with their consumers (generic ODE solvers, stated in
   mathematical terms, are in scope at L2, ADR-0001 amendment 2026-12-13), and consumer-specific kernels and product code stay in the consumer's own repositories (ADR-0001).
9. **Python** under `tools/` must be ruff-clean (lint + format) and pass mypy strict (STD-004).
10. **Commits and merges:** Conventional Commits with a DCO `Signed-off-by:` from the responsible
    person (ORG-002). Commit signing with a registered key is checked in report mode (ORG-005).
    Never set or clear `hold` yourself, never apply `golden-change` to a PR you authored, and never
    edit a checker to make your own PR pass. The maintainer's `golden-change` label is applied by
    the founder, or by the ptpi-reviewer App only under the rule in [GOVERNANCE.md](GOVERNANCE.md)
    (founder decision, 2026-12-18); it counts only if applied after the PR's latest push. How
    merges are decided: [GOVERNANCE.md](GOVERNANCE.md).
11. **Contributions from a consumer organisation** (ADR-0004, ORG-009). A contribution from an
    organisation that consumes this repository (for example DSS) must be **generic mathematics**,
    **written fresh** for this repository (never copied from a file with product context), and
    must **name no consumer product, component, customer or performance figure** anywhere: code, tests,
    docs, commit messages, issues. The contributor runs their organisation's private pre-post
    checklist before every push or post. Each commit carries a DCO sign-off by a person authorised
    to contribute for that organisation, and the organisation's one-off signed contribution
    statement must be on file under `docs/governance/` before its first contribution (template:
    [CONTRIBUTION-STATEMENT-TEMPLATE.md](docs/governance/CONTRIBUTION-STATEMENT-TEMPLATE.md); no
    CLA). **Exception, common ownership** (founder decision, 2026-12-12; ADR-0004): an organisation
    under common ownership with the Institute (both owned by its founder) needs no contribution
    statement while that common ownership lasts, and its commits carry the repository's maintainer
    identity and DCO sign-off (`ferro-fidelity maintainer
    <f2538c750eac43fb@users.noreply.github.com>`), certified by the founder. Every other part of this
    rule still applies. Such contributions are reviewed like any other.

## Where things are
| Path | What |
|---|---|
| `crates/` | Rust workspace (`ferro-fidelity-*` crates) |
| `docs/adr/` | Decisions (MADR 4.0.0) |
| `docs/requirements/` | Requirement catalogue (YAML blocks) and generated TRACE.md |
| `docs/governance/` | Roadmap, move plan, contribution-statement template |
| `docs/standards/` | Rust, Python and testing standards |
| `tests/vectors/` | Golden values with provenance and their schema |
| `ci/` | Ratchet configuration |
| `tools/` | Python tooling (uv project): trace, ratchet, governance, layers, lints |
