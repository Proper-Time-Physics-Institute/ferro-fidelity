<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Roadmap

Nothing here is scheduled until a consumer files a requirement or the maintainer decides it
(ADR-0001: L1 and L2 grow only on filed requirements, and no crate is added without a requirement
and a pre-registered vector file). **Current work: step 4, package A**, by the maintainer's decision
record of 2026-12-06 (issue #2) and FerroAstro's consumer requirement (issue #3), designed in
[ADR-0008](../adr/0008-elementary-and-special-functions.md). The packages come from FerroAstro's (unpublished) solvers scoping proposal of 2026-11-22,
packages A–D, split as decided in the design review (revision 2, 2026-11-23). Package E (jets and the Taylor integrator, NUM-025
there) stays in FerroAstro.

| Step | Content | Layer | Crate | Depends on |
|---|---|---|---|---|
| 0 | Skeleton and gates (done; the placeholder `ferro-fidelity-gate` was removed in step 1) | — | — | — |
| 1 | Move `ferroastro-real` with history ([move plan](MOVE-PLAN-ferroastro-real.md)); enable the f128 job; remove the placeholder (done here; FerroAstro side pending) | L0 | `ferro-fidelity-real` | step 0 |
| 2 | Fixed-point types and their trait (ADR-0007) | L0 | `ferro-fidelity-fixed` | step 0 |
| 3 | Vector harness and the high-precision oracle (ulps and LSBs) | L3 | `ferro-fidelity-vectors`, `ferro-fidelity-oracle` | steps 1, 2 |
| 4 | **A. (current)** Elementary and special functions with stated bounds, in the order of ADR-0008 (sub-steps 4.1–4.8 below) | L0, L1 | `ferro-fidelity-real`, `ferro-fidelity-special` | step 1 |
| 5 | **B.** Generic root finding: bisection, Brent or TOMS 748, safeguarded Newton; every solver returns the bracket or residual it reached and never silently hits an iteration cap. Kepler solvers stay in FerroAstro. | L2 | `ferro-fidelity-roots` | step 4 |
| 6 | **C.** Quadrature: Gauss–Legendre and Gauss–Kronrod with nodes generated in double-double, tanh–sinh for endpoint singularities, an adaptive driver with an error estimate, Clenshaw–Curtis | L2 | `ferro-fidelity-quad` | step 4 |
| 7 | **D.** Weighted least squares, full covariance, condition estimate, rank-deficiency reporting, Cholesky, a small symmetric eigen-solver; generic over `Real`. The Park-2017 estimator stays in FerroAstro. | L2 | `ferro-fidelity-lsq` | step 1 |
| 8 | FFT (from FerroAstro's private radix-2), with a reproducibility contract: fixed summation order, no implicit FMA | L2 | `ferro-fidelity-fft` | step 1 |
| 9 | Counter-based RNG (Philox/Threefry class) from Salmon et al. 2011, with its known-answer vectors | L2 | `ferro-fidelity-rng` | step 0 |

Step 6 may use the root finder of step 5 for its turning-point search: same-layer dependencies
are allowed (maintainer decision of 2026-11-30; DEP-005), provided the graph stays acyclic.

## Step 4 in detail (package A, ADR-0008)

Requirements NUM-004 to NUM-011, API-002, DEP-008 and TST-006; bounds pre-registered in
`tests/vectors/elementary-functions.toml` and `tests/vectors/special-functions.toml` before any
implementation. The L3 oracle crate (step 3) is not a prerequisite: the tests use astro-float
directly and committed mpmath golden tables (ADR-0008, option D1).

| Sub-step | Content | Crate | Requirements |
|---|---|---|---|
| 4.1 | Portable f64 path: every f64 function from the pinned pure-Rust `libm` crate; the reproducibility digest test | `ferro-fidelity-real` | NUM-004, NUM-006 |
| 4.1b | Benchmark the `libm` f64 path against the platform libm, before the crate's first tagged release (speed accepted pending this measurement; no requirement yet). Status: measured ([results](../validation/f64-libm-benchmark.md), bench target `f64_libm_vs_std`); decision pending | `ferro-fidelity-real` | — |
| 4.2 | Double-double `atan`, `tan` | `ferro-fidelity-real` | NUM-005 |
| 4.3 | Double-double `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | `ferro-fidelity-real` | NUM-005 |
| 4.4 | Double-double `cbrt`, `exp2`, `log2`, `log10` | `ferro-fidelity-real` | NUM-005 |
| 4.5 | Golden-table generator (mpmath) under `tools/vectors_gen/`, merged before any table it produces | `tools/` | TST-006 |
| 4.6 | New crate; Carlson's R_F, R_C, R_D, R_J, then Legendre's K, E, F, E(φ, k), Π. Status: first half (the crate, Carlson's integrals, their golden tables and digest set CARLSON) implemented; second half (Legendre's integrals, golden tables ellip_f, ellip_einc, ellip_pi and digest set LEGENDRE) implemented | `ferro-fidelity-special` | DEP-008, API-002, NUM-007, NUM-008 |
| 4.7 | erf, erfc, then Φ and Φ⁻¹. Status: implemented (erf, erfc, norm_cdf, norm_inv; golden tables erf, erfc, ncdf, ncdf_inv and digest set ERF) | `ferro-fidelity-special` | NUM-009, NUM-010 |
| 4.8 | ln Γ and Γ. Status: implemented (ln_gamma, ln_gamma_signed, gamma; coefficient generator tools/gamma_coeffs.py, golden tables lngamma and gamma and digest set GAMMA). Package A is complete apart from 4.1b | `ferro-fidelity-special` | NUM-011 |

Later ADRs: Bessel, hypergeometric and zeta functions, complex arguments, principal values,
incomplete gamma and beta, large-argument reduction for the double-double trigonometric functions,
f128 bounds.
