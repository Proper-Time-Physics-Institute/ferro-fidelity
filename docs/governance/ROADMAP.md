<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Roadmap

Nothing here is scheduled until a consumer files a requirement or the maintainer decides it
(ADR-0001: L1 and L2 grow only on filed requirements, and no crate is added without a requirement
and a pre-registered vector file). Step 7, package D (least squares, Cholesky and a small
symmetric eigen-solver), on FerroAstro's consumer requirement (issue #32), designed in
[ADR-0011](../adr/0011-least-squares.md) (proposed; sub-steps 7.1-7.7 below), is complete. Step 6, package C
(quadrature), on FerroAstro's consumer requirement (issue #21), designed in
[ADR-0010](../adr/0010-quadrature.md) (proposed; sub-steps 6.1-6.6 below), is implemented apart
from 6.5, which ADR-0010 defers. Step 5, package B (generic root finding), on FerroAstro's consumer
requirement (issue #13), designed in [ADR-0009](../adr/0009-root-finding.md), is complete; it
follows step 4, package A (maintainer's decision record of 2026-12-06, issue #2, and FerroAstro's
consumer requirement, issue #3, designed in
[ADR-0008](../adr/0008-elementary-and-special-functions.md)), which is complete apart from 4.1b. The packages come from FerroAstro's (unpublished) solvers scoping proposal of 2026-11-22,
packages A–D, split as decided in the design review (revision 2, 2026-11-23). Package E (jets and the Taylor integrator, NUM-025
there) stays in FerroAstro.

| Step | Content | Layer | Crate | Depends on |
|---|---|---|---|---|
| 0 | Skeleton and gates (done; the placeholder `ferro-fidelity-gate` was removed in step 1) | — | — | — |
| 1 | Move `ferroastro-real` with history ([move plan](MOVE-PLAN-ferroastro-real.md)); enable the f128 job; remove the placeholder (done here; FerroAstro side pending) | L0 | `ferro-fidelity-real` | step 0 |
| 2 | Fixed-point types and their trait (ADR-0007). Status: implemented (`crates/ferro-fidelity-fixed`: `Fixed<I, F>`, `UFixed<I, F>`, the sealed `FixedPoint` trait, `Rounding`, `WideProduct`; requirements NUM-027 to NUM-029, API-006, DEP-012; vectors `tests/vectors/fixed-point.toml` and the golden table `fixed_point`) | L0 | `ferro-fidelity-fixed` | step 0 |
| 3 | Vector harness and the high-precision oracle (ulps and LSBs). The oracle is designed in [ADR-0014](../adr/0014-high-precision-oracle.md) (in parallel with steps 7, 10 and 11, maintainer decision 2026-12-14). Status of the oracle: implemented (`crates/ferro-fidelity-oracle`: the measures `ulps_binade`, `ulps_spacing`, `rel_u2`, `lsb_error` and their signed and binary64 forms, the report-only sweeps, the astro-float cross-check and the compile-time check that fixed point is not `Real`; requirements NUM-037 to NUM-039, API-008, DEP-014; vectors `tests/vectors/oracle.toml` and digest set ORACLE). The vector harness gets its own ADR later | L3 | `ferro-fidelity-vectors`, `ferro-fidelity-oracle` | steps 1, 2 |
| 4 | **A.** Elementary and special functions with stated bounds, in the order of ADR-0008 (sub-steps 4.1–4.8 below) | L0, L1 | `ferro-fidelity-real`, `ferro-fidelity-special` | step 1 |
| 5 | **B. (current)** Generic root finding: bisection, Brent or TOMS 748, safeguarded Newton; every solver returns the bracket or residual it reached and never silently hits an iteration cap. Kepler solvers stay in FerroAstro. Designed in [ADR-0009](../adr/0009-root-finding.md) (sub-steps 5.1–5.6 below) | L2 | `ferro-fidelity-roots` | step 4 |
| 6 | **C.** Quadrature: Gauss–Legendre and Gauss–Kronrod with nodes generated in double-double, tanh–sinh for endpoint singularities, an adaptive driver with an error estimate, Clenshaw–Curtis (deferred by ADR-0010). Designed in [ADR-0010](../adr/0010-quadrature.md) (sub-steps 6.1–6.6 below) | L2 | `ferro-fidelity-quad` | step 4 |
| 7 | **D.** Weighted least squares, full covariance, condition estimate, rank-deficiency reporting, Cholesky, a small symmetric eigen-solver; generic over `Real`. The Park-2017 estimator stays in FerroAstro. Designed in [ADR-0011](../adr/0011-least-squares.md) (sub-steps 7.1–7.7 below). Status: complete (7.7 done) | L2 | `ferro-fidelity-lsq` | step 1 |
| 8 | FFT (from FerroAstro's private radix-2), with a reproducibility contract: fixed summation order, no implicit FMA | L2 | `ferro-fidelity-fft` | step 1 |
| 9 | Counter-based RNG (Philox/Threefry class) from Salmon et al. 2011, with its known-answer vectors | L2 | `ferro-fidelity-rng` | step 0 |
| 10 | Generic ODE solvers: DOPRI5 and DOP853 with error control, dense output, switching-function events and variational (forward-sensitivity) augmentation; Gragg–Bulirsch–Stoer, variable-order Adams and stiff methods deferred. In scope by the ADR-0001 amendment of 2026-12-13 (founder decision). Designed in [ADR-0012](../adr/0012-generic-ode-solvers.md) (sub-steps 10.1–10.5 below). **FerroAstro's milestone M5 depends on this step** (FerroAstro ADR-0020, NUM-026 to NUM-029) | L2 | `ferro-fidelity-ode` | steps 1, 5 |
| 11 | Dual-number `Real` backend: `Dual<R, N>` implementing `Real` with first-order forward-mode derivatives, value part bit-identical to the base backend, stated accuracy for every derivative rule. Designed in [ADR-0013](../adr/0013-dual-number-real-backend.md) (sub-steps 11.1–11.4 below). **FerroAstro's M5 Jacobians of the 1PN, Lense–Thirring and tidal terms depend on it** (FerroAstro ADR-0020, D-C). Placement and position: founder decision 2026-12-13, recorded in the maintainer session's questionnaire, recorded as D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716). Position: **right after step 10, before 8 and 9** (below). Depends on step 1 for the crate (`ferro-fidelity-real` is its only dependency, DEP-013) and on step 4 only for the ADR-0008 bounds and domains of `ferro-fidelity-real`'s elementary functions, already in place; not on `ferro-fidelity-special` | L0 | `ferro-fidelity-dual` | step 1 (step 4 for the ADR-0008 domains only) |

Step 6 may use the root finder of step 5 for its turning-point search: same-layer dependencies
are allowed (maintainer decision of 2026-11-30; DEP-005), provided the graph stays acyclic.
ADR-0010 does not use that edge: turning points are the caller's, so `ferro-fidelity-quad` depends
only on `ferro-fidelity-real` (DEP-010).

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

## Step 5 in detail (package B, ADR-0009)

Requirements NUM-012 to NUM-015, API-003 and DEP-009; bounds, evaluation targets and termination
reasons pre-registered in `tests/vectors/root-finding.toml` before any implementation. **Status:
sub-steps 5.1-5.6 implemented; step 5 is complete.** The exact-zero termination rows (the
tiny-scale runs of TOMS 748 and Brent and the seeded run of ROOTS-DD-APS-P05-EVALS-NEWTON end with an
exact zero where their rows registered bracket width) were corrected post hoc by maintainer decision
of 2026-12-06 to accept bracket width or exact zero, with no bound changed; see 5.3-5.5. **Current**,
after package A, on FerroAstro's consumer requirement (issue #13, `consumer:ferroastro`,
`layer:L2`; ADR-0001 growth rule). The default solver is TOMS
748 (Alefeld, Potra & Shi 1995, Algorithm 4.2); bisection is always available; Brent is the
alternative; Kepler's equation stays in FerroAstro.

| Sub-step | Content | Crate | Requirements |
|---|---|---|---|
| 5.1 | Golden-table generator (mpmath) for the roots without a closed form (APS 1995 problems 1, 2, 6, 8, 9, 10, 14) under `tools/vectors_gen/`, merged before the table it produces | `tools/` | TST-006, NUM-012 |
| 5.2 | New crate; result types (`RootResult`, `Bracket`, `Termination`), options, tolerance floors, the cap N from binary exponents, bisection; the behaviour rows (even root, exact zero, NaN, cap, invalid end). Status: implemented (crate, `bisect`, the behaviour rows and the bisection runs of the APS and stress rows in f64 and double-double; golden table aps_roots generated and pinned) | `ferro-fidelity-roots` | DEP-009, API-003, NUM-014 |
| 5.3 | TOMS 748 (`find_root`), with the APS 1995 suite in f64 (published counts) and double-double. Status: implemented (`toms748`, `find_root`; the TOMS 748 runs of the APS and stress rows in f64 and double-double within their error rows, the f64 published-count rows and the double-double 2c + 8 rows, the guaranteed bound 4(N + 2) + 3; behaviour and property tests). The two tiny-scale runs end with an exact zero at the first secant point; their rows were corrected post hoc (maintainer decision, 2026-12-06) to accept bracket width or exact zero, and every TOMS 748 run is checked against ROOTS-TERMINATION-MISMATCHES | `ferro-fidelity-roots` | NUM-012, NUM-014 |
| 5.4 | Brent's method (Brent 1971) on the same suite. Status: implemented (`brent`, the procedure `zero` of Brent 1971; the Brent runs of the APS and stress rows in f64 and double-double within their error rows, the f64 published-count rows (APS 1995 column BR) and the double-double 2c + 8 rows, the guaranteed bound 2(N + 1)² + 2; behaviour and property tests). As for TOMS 748, the two tiny-scale runs end with an exact zero, which their corrected rows accept; every Brent run is checked against ROOTS-TERMINATION-MISMATCHES | `ferro-fidelity-roots` | NUM-012, NUM-014 |
| 5.5 | Safeguarded Newton on a bracket. Status: implemented (`newton_bracketed`, ADR-0009's safeguard: the Newton step from the seed, then from the best end, accepted only when finite, strictly inside, at most half the step before last and when the bracket has halved within 4 iterations, otherwise a bisection; the closing evaluation at δ; default cap 5(N + 2) + 4; the Newton runs of the APS and stress rows in f64 and double-double within their error rows, the two double-double -EVALS-NEWTON rows, the guaranteed bound; behaviour and property tests with lying derivatives). The seeded run of ROOTS-DD-APS-P05-EVALS-NEWTON ends with an exact zero (within its count); the row was corrected post hoc (maintainer decision, 2026-12-06) to accept bracket width or exact zero, and its termination is checked | `ferro-fidelity-roots` | NUM-013, NUM-014 |
| 5.6 | Digest set ROOTS (evaluation points and results, f64 and double-double), also in the `digest (aarch64)` job. Status: implemented (`crates/ferro-fidelity-roots/tests/reproducibility_digest.rs`: every solver, Newton unseeded and seeded, on the APS and stress cases and on behaviour cases, hashing every evaluation point and every result field; regression pins ROOTS-F64-REPRO-DIGEST and ROOTS-DD-REPRO-DIGEST set before merge, identical in debug and release, with `-C target-cpu=native` and with both feature sets; run in the `digest (aarch64)` job and in the rust job's digest step without std) | `ferro-fidelity-roots` | NUM-015 |

## Step 6 in detail (package C, ADR-0010)

Requirements NUM-016 to NUM-020, API-004 and DEP-010; error bounds, estimate flags, evaluation
targets and termination reasons pre-registered in `tests/vectors/quadrature.toml` before any
implementation, on FerroAstro's consumer requirement (issue #21, `consumer:ferroastro`,
`layer:L2`). The test suite is Bailey, Jeyabalan & Li 2005's problems 1-14 plus integrals with
closed forms chosen in ADR-0010 (apsidal-type inverse-square-root singularities at both ends, a
peak, an oscillatory, Runge's function, a Gaussian on the line, a jump) and behaviour cases.
**Status: designed (ADR-0010 proposed); the generator of 6.1, the crate of 6.2 (types, run-time Gauss–Legendre rule, committed Kronrod tables), the adaptive Gauss–Kronrod driver of 6.3, tanh–sinh of 6.4 and the digest set QUAD of 6.6 implemented.**

| Sub-step | Content | Crate | Requirements |
|---|---|---|---|
| 6.1 | Generator (mpmath) under `tools/vectors_gen/` for the Gauss–Kronrod tables (G7K15 to G30K61: the Stieltjes polynomial solved exactly in rational arithmetic, roots and weights at 256 and 384 bits, 45 digits) and the Gauss–Legendre reference nodes (n = 5 to 128), with numerical checks of every closed form of the vector file; merged before the tables it produces. Status: implemented (`tools/vectors_gen/quadrature.py` and `kronrod_rust.py`: tables `gauss_kronrod` and `gauss_legendre`, the Rust double-word emitter `rust-kronrod`, `closed-forms`; tests in `tools/tests/test_vectors_gen_quadrature.py`); the tables landed with 6.2 | `tools/` | TST-006, NUM-016 |
| 6.2 | New crate; result types (`QuadResult`, `Termination`, `RuleSum`), options and tolerance floors, the point closure, run-time Gauss–Legendre nodes (Newton on P_n), the fixed Gauss–Legendre rule; the Kronrod tables committed and checked; behaviour rows. Status: implemented (`crates/ferro-fidelity-quad`: `gauss_legendre_nodes` with its `NodeReport`, `gauss_legendre_rule`, `KronrodPair::table` from the generated `src/kronrod_tables.rs`; the tables `gauss_kronrod` and `gauss_legendre` committed under `tests/vectors/golden/` and pinned in `tests/vectors/quad-references.toml`; the rows QUAD-*-GL-NODES-ERR, -GL-WEIGHTS-ERR, -POLY-GL*-ERR, -BJL0[1-4]-GL*-ERR, QUAD-GK-TABLE-ROUNDING and QUAD-*-GK-EXACTNESS pass, and the input-rule rows on the fixed rule); QUAD-*-POLY-K*-ERR need the Kronrod rule of 6.3. The Newton stopping test was corrected by maintainer decision of 2026-12-06 to |Δx| ≤ 2·EPSILON·max(|x|, 1/8) (the purely relative test left f64 n = 124 `NotConverged`); every order converges for n ≤ 1000 (f64) and n ≤ 256 (double-double) | `ferro-fidelity-quad` | DEP-010, API-004, NUM-016, NUM-019 |
| 6.3 | Gauss–Kronrod rule and the globally adaptive driver (heap in a caller slice, 256-segment default, end-relative offsets, infinite-interval map); the GK, GKPLAIN and GK256 rows in f64 and double-double. Status: implemented (`src/adaptive.rs`: `gauss_kronrod_rule`, `integrate`, `integrate_with_workspace`, `Segment`, `default_max_evals`; tests `num017_gauss_kronrod_driver.rs`, `num019_gauss_kronrod_behaviour.rs` and the driver runs of `api004_num019_behaviour.rs`). Every GK, GKPLAIN and GK256 row passes in f64 and double-double: largest |Î − I|/τ 0.15 (f64) and 0.16 (double-double) on the converging runs against bounds of 1.1-10 and 1.2-10, every registered estimate covers the error (largest |Î − I|/Ê 0.65), every run ends with its registered termination; the evaluations and segments equal the calibration model's on every run (QUAD-DD-APSIDAL1-GKPLAIN differed, 11315 against 11253, within the target 22537, until the model's tie-break was aligned with ADR-0010's total tie-break on 2026-12-06; the model now gives 11315 and 183 segments). Also the rows QUAD-*-POLY-K*-ERR deferred from 6.2 (4.2 and 1.8 against 23 and 39), the behaviour rows (NaN, ±∞, budget, blind bump, divergent) and the driver runs of QUAD-EQUAL-ENDS-EVALS, QUAD-INVALID-NAN-END-EVALS and QUAD-REVERSED-MISMATCHES; property tests on random intervals, integrands, capacities and budgets | `ferro-fidelity-quad` | NUM-017, NUM-019 |
| 6.4 | Tanh–sinh with level refinement, complements from `exp`, point and plain closures; the TS and TSPLAIN rows. Status: implemented (`src/tanh_sinh.rs`: `tanh_sinh`, `tanh_sinh_node_count`; tests `num018_tanh_sinh.rs` and `num019_tanh_sinh_behaviour.rs`). Every TS and TSPLAIN row passes in f64 and double-double: largest \|Î − I\|/τ 3.3·10⁻⁴ (f64) and 9.4·10⁻⁴ (double-double) on the converging runs against bounds of 1.1 and 1.2, every registered estimate covers the error (largest \|Î − I\|/Ê 0.021), every run ends with its registered termination, and the evaluations, the level and the termination equal the calibration model's on all 48 runs and on the behaviour rows (NaN, ±∞, budget, blind bump, divergent, equal, NaN and reversed ends); property tests on random intervals, integrands, closures, levels and budgets. The test integrand of BJL14 returns +0 where e^(−t) underflows (the double-double `cos` has no stated bound beyond \|t\| = 10⁴ and gives NaN at the ray's outermost level-0 node, t ≈ 10³⁷) | `ferro-fidelity-quad` | NUM-018, NUM-019 |
| 6.5 | Clenshaw–Curtis: **deferred** by ADR-0010 (no consumer need yet; run-time weights without allocation cost O(N²) cosines per level); a later ADR may reinstate it with its own vectors | — | — |
| 6.6 | Digest set QUAD (evaluation points and every result field, f64 and double-double), also in the `digest (aarch64)` job. Status: implemented (`crates/ferro-fidelity-quad/tests/reproducibility_digest.rs`: Gauss–Legendre nodes and the fixed rule, every Gauss–Kronrod pair, `integrate`, `integrate_with_workspace` and `tanh_sinh` with plain and point closures on every case of the GK and TS rows and on behaviour cases, all nine termination reasons, hashing every evaluation point (with both distances for a point closure) and every result field; regression pins QUAD-F64-REPRO-DIGEST and QUAD-DD-REPRO-DIGEST set before merge, identical in debug and release, with `-C target-cpu=native` and with both feature sets; inputs chosen to avoid the open double-double defects #26 and #28; run in the `digest (aarch64)` job and in the rust job's digest step without std) | `ferro-fidelity-quad` | NUM-020 |

## Step 7 in detail (package D, ADR-0011)

Requirements NUM-021 to NUM-026, API-005 and DEP-011, on FerroAstro's consumer requirement (issue
#32, `consumer:ferroastro`, `layer:L2`). Unlike step 6, ADR-0011 registers no vector values: it
names the rows, their quantities, bound formulas and targets, and the values come from the
generator of 7.1 and are committed in 7.2, before any implementation (TST-002). The test suite is
the families of ADR-0011 (WELL, GRADED, NEARRANK, RANKDEF, KAHAN, TRENDHARM, GLS, CHOL, EIG and
behaviour cases) and the NIST StRD linear regression data sets (Norris, Pontius, NoInt1, NoInt2,
Filip, Longley, Wampler1-5). **Status: sub-steps 7.1-7.7 implemented; step 7 is complete (ADR-0011 proposed).** The generator and calibration model of 7.1 implemented; 7.2 pre-registers the vector file and the golden tables (no Rust); 7.3 implements the crate with Cholesky, its solve and the Hager–Higham condition estimate, and verifies the provisional double-double CHOL statuses and columns against the Rust output (no difference); 7.4 implements the least-squares solver (Householder QR with column pivoting on the equilibrated design, diagonal weights with row sorting, rank, status, residuals), verifies the provisional double-double least-squares statuses and ranks against the Rust output (79 runs, no difference), checks the Rust `-BWD` export with the generator and runs the rows of the full tables in the `lsq generator` job, a required check since 2026-12-08 (the 7.4 entry condition); 7.5 implements the unscaled covariance (E1) and the whitening by the Cholesky factor of a full V (B1, with `CovarianceNotPositiveDefinite` and `κ̂₁(R_V)`), verifies the provisional double-double GLS statuses and ranks against the Rust output (4 -STATUS and 3 -RANK rows, no difference), adds the GLS runs to `LSQ-STATUS-MISMATCHES`, the `-OPS` test and the `-BWD` export, and re-establishes the rows 7.4 evaluated only in part (listed in the 7.5 row); 7.6 implements the cyclic Jacobi symmetric eigen-solver (G1, `symmetric_eigen`), passes every EIG row in f64 and double-double (largest measure/bound: -EIG-REL 1.7·10⁻⁴, -EIG-VEC 5.8·10⁻⁴, -EIG-ABS 5.5·10⁻², -EIG-ORTH 0.56, -EIG-RESID 0.11 in f64; 7.8·10⁻⁶, 3.3·10⁻⁵, 5.5·10⁻³, 8.7·10⁻², 8.8·10⁻³ in double-double) and the eigen behaviour rows, verifies the provisional double-double EIG statuses and sweeps against the Rust output (11 -STATUS rows, no difference; every run within its -SWEEPS row, the sweeps equal to the model's count except EIG-RANKONE-N8, 2 against 3, and the rotations equal to the model's on every run, f64 and double-double), and adds the eigen runs to `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES`, `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` and `LSQ-STATUS-MISMATCHES`; the eigen tests read every problem of `lsq_eig.csv`, so problems added to the table later are run without a code change; 7.7 adds the digest set LSQ (below).
Note for 7.2 (2026-12-07): the full tables of the 7.1 generator are large, `lsq_well` 453 816 rows
(34 MB) and `lsq_trendharm` 430 522 rows, the other eight about 69 000 rows together; how to commit
them (as they are, compressed, a stratified subset with the full byte check in CI, or hashes plus
regeneration) is decided in 7.2 (ADR-0011, Evidence).
Note for 7.2 (2026-12-08; maintainer decisions relayed 2026-12-08): option (c), a stratified subset.
The rule is in the generator (`vectors_gen.lsq_vectors.keep_row`): every problem with m <= 128 and
every Cholesky and eigen problem whole; for m > 128 the scalar references, exponents and solution x
of every problem, the data b of every TRENDHARM problem, and the other rows of one sampled problem
per stratum (family, m, precision) with m <= 4096, never the TRENDHARM design (revised at the
referee's review of PR #37). Committed: eight tables whole, `lsq_well` and `lsq_trendharm` as
subsets, 10 807 622 bytes in all (the aim of about 5 MB is not reachable with every small problem whole);
each committed file and each full table pinned in `tests/vectors/least-squares.toml`; the CI job
`lsq generator` regenerates the full tables and the vector file byte for byte. The double-double
statuses, ranks, columns and sweeps are registered as provisional calibrations, verified against
the Rust double-double output in 7.3 (Cholesky), 7.4 (least squares), 7.5 (GLS) and 7.6 (eigen),
not in 7.2, which lands no Rust; the `-BWD` export format and its consumer land in 7.2, the check
of the Rust export in 7.4 (7.5 for GLS). The rows of the 22 WELL m = 512 problems not sampled and
the TRENDHARM m = 12 500 `-RES` rows have their inputs or references only in the regenerated full
tables (entry condition in the 7.4 row; ADR-0011, Evidence).
Maintainer decisions relayed 2026-12-06 (ADR-0011 DP-1 to DP-4): default rank tolerance
max(m, n)·EPSILON; a provable constant in the least-squares backward error before anything ships,
derived in ADR-0011 Appendix A (N_T = n(5m + 32) + 2, ε_T = √n·γ_(N_T); no c = 1); eigen-solver
capped at n = 64 (`DimensionTooLarge` above); the basic solution for a rank-deficient solve,
minimum-norm deferred.

| Sub-step | Content | Crate | Requirements |
|---|---|---|---|
| 7.1 | Generator (mpmath) under `tools/vectors_gen/`: the test matrices of every family (double-word inputs where 53 bits do not suffice), the NIST StRD files committed under `tests/vectors/nist-strd/` (public domain, 28 318 bytes; corrected 2026-12-07: first planned as downloads) with pinned SHA-256 and their certified values checked against a 45-digit solution, reference solutions by QR at 256 and 384 bits and by the normal equations at 768 bits (agreeing to 45 digits), κ₂, backward errors, exact rational ranks and Cholesky factors, eigen-decompositions at 256 and 384 bits; the calibration model (the algorithms of ADR-0011 at 53 and 106 bits) for statuses, ranks, sweeps, estimator ratios and operation counts, with a check that it sees no underflow on any registered row; the numerical check of ADR-0011 Appendix A (observed backward errors below γ_(5L+31) per reflector and γ_(N_T) per solve); pytest checks; merged before anything it produces | `tools/` | TST-006, NUM-021 |
| 7.2 | Pre-registration: `tests/vectors/least-squares.toml` (every row of ADR-0011's Evidence section, f64 and double-double, with bound units built on ε_T = √n·γ_(N_T) of ADR-0011 Appendix A, targets and the model's hash where calibrated) and the golden tables under `tests/vectors/golden/`, before any Rust | `tests/` | TST-002, NUM-021 to NUM-025 |
| 7.3 | New crate; result and status types, options, workspace sizing, input validation and the behaviour rows; Cholesky, its solve and the Hager–Higham condition estimator (CHOL rows); the double-double CHOL statuses and columns compared with the provisional calibration of 7.2 (corrected 2026-12-08) | `ferro-fidelity-lsq` | DEP-011, API-005, NUM-022, NUM-024 |
| 7.4 | Householder QR with column pivoting on the equilibrated design, rank and status, diagonal weights with row sorting, residuals (WELL, GRADED, NEARRANK, RANKDEF, KAHAN, TRENDHARM, NIST estimate rows); the double-double statuses and ranks compared with the provisional calibration of 7.2 and the `-BWD` export checked by the generator (corrected 2026-12-08); entry condition for the rows whose data are not committed (the 22 WELL m = 512 problems not sampled, the TRENDHARM m = 12 500 `-RES` rows): a Rust test reads the regenerated full tables after checking them against `LSQ-GOLDEN-*-FULL-ROWS`, runs in a required status check (`lsq generator (full check, TST-006)`, made a required check in the Protect Main ruleset on 2026-12-08 by maintainer decision, before 7.4 merged), and fails, never skips, when the tables are absent; rows evaluated in 7.3 for their Cholesky runs only, whose least-squares runs land here (added 2026-12-08 at the review of PR #39): `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES`, `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES`, `LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES` and `LSQ-STATUS-MISMATCHES` (its least-squares `-STATUS` rows); the tests to extend are `zero_dimension_cholesky_runs`, `wrong_length_cholesky_runs` and `workspace_short_cholesky_runs` in `crates/ferro-fidelity-lsq/tests/api005_num024_cholesky_behaviour.rs` and `status_mismatches_over_cholesky_runs` in `crates/ferro-fidelity-lsq/tests/num024_cholesky.rs`, each counting every run of its row once all its solvers exist | `ferro-fidelity-lsq` | NUM-021, NUM-022 |
| 7.5 | Covariance and whitening by Cholesky of a full V (COV, NIST -SIGMA and GLS rows); the double-double GLS statuses and the GLS `-BWD` export likewise (corrected 2026-12-08); `LSQ-STATUS-MISMATCHES` (in `status_mismatches_over_cholesky_runs`) and the V runs of `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` and `LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES` gain the GLS runs here if 7.4 has not covered them (added 2026-12-08); rows that 7.4 evaluates only in part and 7.5 re-establishes (added 2026-12-08 at the referee's review of PR #43): the clause "covariance NaN" of `LSQ-BEHAV-ZERO-DESIGN-MISMATCHES` (in `zero_design_is_rank_zero`), the 55 double-double NIST `-CERT-SD-J<j>` rows (with the `-SIGMA-J<j>` rows), the three `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` runs with `V` short, the whitened residuals short and the covariance short (vacuous in 7.4, where `Weights::Covariance` and a requested covariance are `InvalidInput` anyway; `wrong_length_lsq_mismatches` in `crates/ferro-fidelity-lsq/tests/common/lsq.rs`), and the f64 `-OPS` counts measured again with the covariance requested (7.4 counts them without it; the bound's F includes the covariance term) | `ferro-fidelity-lsq` | NUM-021, NUM-023 |
| 7.6 | Cyclic Jacobi symmetric eigen-solver, n ≤ 64 (EIG rows); the double-double statuses and sweeps compared with the provisional calibration of 7.2 (corrected 2026-12-08); rows evaluated in 7.3 for their Cholesky runs only, whose eigen runs land here (added 2026-12-08 at the review of PR #39): `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES`, `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` and `LSQ-STATUS-MISMATCHES` (its EIG `-STATUS` rows; `LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES` has no eigen run); the tests to extend are `zero_dimension_cholesky_runs` and `wrong_length_cholesky_runs` in `crates/ferro-fidelity-lsq/tests/api005_num024_cholesky_behaviour.rs` and `status_mismatches_over_cholesky_runs` in `crates/ferro-fidelity-lsq/tests/num024_cholesky.rs`. Status: implemented (`src/eigen.rs`: `symmetric_eigen`; tests `num025_eigen.rs` and `api005_num025_eigen_behaviour.rs`, and the eigen runs added to the three tests named; results in the step status above) | `ferro-fidelity-lsq` | NUM-025 |
| 7.7 | Digest set LSQ (every entry point and result field, f64 and double-double), also in the `digest (aarch64)` job. Status: implemented (`crates/ferro-fidelity-lsq/tests/reproducibility_digest.rs`: the workspace-size functions and rank-tolerance options, `cholesky` and `cholesky_solve`, `solve_least_squares` and `symmetric_eigen` (with and without eigenvectors) on every problem of the committed golden tables whose inputs are committed, a frozen list of names in the test (the 22 WELL m = 512 problems not sampled are not in it), and on behaviour cases that give every status of the four status types in f64 and every status but `Overflow` in double-double, hashing every output slice, every result field and the workspace contents the solver documents on return; regression pins LSQ-F64-REPRO-DIGEST and LSQ-DD-REPRO-DIGEST and their run counts set before merge, identical in debug and release, with `-C target-cpu=native` and with both feature sets; inputs chosen to avoid the open double-double defects of issue #26, the overflow and near-threshold cases in f64 only; run in the `digest (aarch64)` job and in the rust job's digest step without std; ADR-0011 clarified 2026-12-18 on the digest set and on the true ζ of G1, as recorded at the review of PR #67) | `ferro-fidelity-lsq` | NUM-026 |

## Step 10 in detail (generic ODE solvers, ADR-0012)

Added 2026-12-13 after the founder decided that generic ODE solvers belong here at L2 (ADR-0001
amendment). **Order (founder decisions, 2026-12-13):** finish step 7, then **this step** (10, ODE),
then step 11 (dual-number backend), then step 8 (FFT), then step 9 (RNG). The step numbers are
unchanged; steps 10 and 11 are taken before 8 and 9 because FerroAstro's M5 depends on them
(FerroAstro ADR-0020, D-E and D-F).

| Sub-step | Content | Crate | Requirements |
|---|---|---|---|
| 10.1 | Generator (mpmath) under `tools/vectors_gen/`: the DOPRI5 rationals and the DOP853 table as double-word pairs, verified by the order conditions of the main, embedded and continuous-extension weights in at least 50-digit arithmetic; reference solutions of the registered problems (closed forms, `mpmath.odefun`); the calibration model at 53 and 106 bits; merged before anything it produces | `tools/` | TST-006, NUM-030, NUM-031 |
| 10.2 | Pre-registration: `tests/vectors/ode.toml` (every row of ADR-0012's Evidence section, f64 and double-double) and the API and DEP requirements of the crate, before any Rust | `tests/` | TST-002, NUM-030 to NUM-033 |
| 10.3 | New crate; result, termination, option, tolerance and workspace types, the behaviour rows; DOPRI5 and DOP853 with the controller (order, accuracy and proportionality rows) | `ferro-fidelity-ode` | NUM-030 |
| 10.4 | Dense output and events (on `ferro-fidelity-roots`); variational augmentation; checkpoints | `ferro-fidelity-ode` | NUM-031, NUM-032 |
| 10.5 | Digest set ODE (f64 and double-double), also in the `digest (aarch64)` job; invariance and resume tests | `ferro-fidelity-ode` | NUM-033 |

## Step 11 in detail (dual-number `Real` backend, ADR-0013)

Added 2026-12-13 after the founder placed the production dual-number type in ferro-fidelity L0 (founder decision 2026-12-13, recorded in the maintainer session's questionnaire, recorded as D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716)).
**Position: founder decision 2026-12-13, recorded in the maintainer session's questionnaire, recorded as D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716).** Step 11 comes **right after step 10**. The order is
now: finish step 7, then step 10 (ODE), then step 11 (dual-number backend), then step 8 (FFT), then
step 9 (RNG). FerroAstro's M5 needs both the ODE layer and the dual-number Jacobians, and neither
FFT nor RNG blocks M5.

| Sub-step | Content | Crate | Requirements |
|---|---|---|---|
| 11.1 | Generator (mpmath) under `tools/vectors_gen/`: per-operation derivative golden tables at >= 256 bits on the ADR-0008 domains, the composition functions and their derivatives, the calibration model at 53 and 106 bits; merged before anything it produces | `tools/` | TST-006, NUM-035 |
| 11.2 | Pre-registration: `tests/vectors/dual.toml` (value-bit, derivative-error, convention, composition and central-difference rows, f64 and double-double), before any Rust | `tests/` | TST-002, NUM-034, NUM-035, API-007 |
| 11.3 | New crate: the type, its `Real` implementation with every derivative rule, the conventions, the chunked Jacobian helper; the ADR-0002 documentation paragraph in `ferro-fidelity-real` | `ferro-fidelity-dual` | NUM-034, NUM-035, API-007, DEP-013 |
| 11.4 | Digest set DUAL (value and derivative bits, f64 and double-double), also in the `digest (aarch64)` job | `ferro-fidelity-dual` | NUM-036 |

Later ADRs: Bessel, hypergeometric and zeta functions, complex arguments, principal values,
incomplete gamma and beta, large-argument reduction for the double-double trigonometric functions,
f128 bounds.
