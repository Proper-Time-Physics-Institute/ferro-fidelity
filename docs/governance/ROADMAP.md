<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Roadmap

Nothing here is scheduled until a consumer files a requirement (ADR-0001: L1 and L2 grow only on
filed requirements, and no crate is added without a requirement and a pre-registered vector
file). The packages come from FerroAstro's (unpublished) solvers scoping proposal of 2026-11-22,
packages A–D, split as decided in the design review (revision 2, 2026-11-23). Package E (jets and the Taylor integrator, NUM-025
there) stays in FerroAstro.

| Step | Content | Layer | Crate | Depends on |
|---|---|---|---|---|
| 0 | Skeleton and gates (done; the placeholder `ferro-fidelity-gate` was removed in step 1) | — | — | — |
| 1 | Move `ferroastro-real` with history ([move plan](MOVE-PLAN-ferroastro-real.md)); enable the f128 job; remove the placeholder (done here; FerroAstro side pending) | L0 | `ferro-fidelity-real` | step 0 |
| 2 | Fixed-point types and their trait (ADR-0007) | L0 | `ferro-fidelity-fixed` | step 0 |
| 3 | Vector harness and the high-precision oracle (ulps and LSBs) | L3 | `ferro-fidelity-vectors`, `ferro-fidelity-oracle` | steps 1, 2 |
| 4 | **A.** Elementary and special functions with stated bounds: extend the double-double set (tan, atan, hyperbolics, cbrt), a portable in-crate f64 path, large-argument reduction or a documented domain error, elliptic integrals (Carlson forms), erf/erfc, the normal CDF and its inverse, gamma | L1 | `ferro-fidelity-special` | steps 1, 3 |
| 5 | **B.** Generic root finding: bisection, Brent or TOMS 748, safeguarded Newton; every solver returns the bracket or residual it reached and never silently hits an iteration cap. Kepler solvers stay in FerroAstro. | L2 | `ferro-fidelity-roots` | step 4 |
| 6 | **C.** Quadrature: Gauss–Legendre and Gauss–Kronrod with nodes generated in double-double, tanh–sinh for endpoint singularities, an adaptive driver with an error estimate, Clenshaw–Curtis | L2 | `ferro-fidelity-quad` | step 4 |
| 7 | **D.** Weighted least squares, full covariance, condition estimate, rank-deficiency reporting, Cholesky, a small symmetric eigen-solver; generic over `Real`. The Park-2017 estimator stays in FerroAstro. | L2 | `ferro-fidelity-lsq` | step 1 |
| 8 | FFT (from FerroAstro's private radix-2), with a reproducibility contract: fixed summation order, no implicit FMA | L2 | `ferro-fidelity-fft` | step 1 |
| 9 | Counter-based RNG (Philox/Threefry class) from Salmon et al. 2011, with its known-answer vectors | L2 | `ferro-fidelity-rng` | step 0 |

Step 6 may use the root finder of step 5 for its turning-point search: same-layer dependencies
are allowed (maintainer decision of 2026-11-30; DEP-005), provided the graph stays acyclic.
